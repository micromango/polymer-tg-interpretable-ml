import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from rdkit import Chem
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.featurizer import (  # noqa: E402
    build_oligomer,
    clean_feature_matrix,
    extract_fingerprints,
    extract_rdkit_parallel,
)
from src.run_experiments import compute_max_tanimoto, metrics_dict, run_cqr_leak_free  # noqa: E402
from src.virtual_screening import compute_pareto_front, generate_novel_library  # noqa: E402

warnings.filterwarnings("ignore")
RES_DIR = BASE_DIR / "results_sci"


def main():
    t0 = time.time()
    print("=== Completing Virtual Screening & Master Summary ===", flush=True)
    df = pd.read_csv(RES_DIR / "curated_dataset.csv")
    bench_df = pd.read_csv(RES_DIR / "model_benchmark.csv")
    te_rand_df = pd.read_csv(RES_DIR / "test_predictions_random_uq.csv")
    ablation_df = pd.read_csv(RES_DIR / "ablation_results.csv")
    comm_df = pd.read_csv(RES_DIR / "commercial_polymers.csv")

    smiles_list = df["canon_smiles"].tolist()
    y = df["Tg"].values
    n_polymers = len(df)

    # 1. Generate novel library & compute ALL trimers + fingerprints BEFORE joblib multiprocessing
    print("Generating strictly novel virtual screening polymer library...", flush=True)
    df_virt = generate_novel_library(set(smiles_list))
    v_smiles = df_virt["SMILES"].tolist()
    print(f"Generated {len(df_virt)} strictly novel, chemically valid linear polymers!", flush=True)
    print(df_virt["Design_Class"].value_counts().to_dict(), flush=True)

    print("Building trimers & fingerprints for experimental + virtual sets...", flush=True)
    exp_trimers = [build_oligomer(s, n_units=3, cap=True) for s in smiles_list]
    virt_trimers = [build_oligomer(s, n_units=3, cap=True) for s in v_smiles]

    fp_cols = [f"ECFP_{i}" for i in range(1024)] + [f"MACCS_{i}" for i in range(167)]
    X_fp_arr, fps_rdkit = extract_fingerprints(exp_trimers, n_bits=1024, radius=2)
    X_vfp_arr, virt_fps = extract_fingerprints(virt_trimers, n_bits=1024, radius=2)
    v_sim = compute_max_tanimoto(virt_fps, fps_rdkit)

    # 2. Extract RDKit 2D + PolyNorm in parallel for both experimental and virtual sets
    print("Extracting Trimer RDKit 2D + PolyNorm descriptors in parallel...", flush=True)
    X_f2_tri, X_pn_tri = extract_rdkit_parallel(smiles_list, as_trimer=True, n_units=3, n_jobs=4)
    X_f3_tri_pn = pd.concat([X_f2_tri.reset_index(drop=True), X_pn_tri.reset_index(drop=True)], axis=1)
    X_f3_all, [], f3_all_cols = clean_feature_matrix(X_f3_tri_pn, [])
    X_hyb_all = pd.concat([X_f3_all.reset_index(drop=True), pd.DataFrame(X_fp_arr, columns=fp_cols)], axis=1)

    X_vf2, X_vpn = extract_rdkit_parallel(v_smiles, as_trimer=True, n_units=3, n_jobs=4)
    X_vf3 = pd.concat([X_vf2.reset_index(drop=True), X_vpn.reset_index(drop=True)], axis=1)
    X_vf3 = X_vf3[f3_all_cols].fillna(X_f3_all.median()).fillna(0.0)
    X_vhyb = pd.concat([X_vf3.reset_index(drop=True), pd.DataFrame(X_vfp_arr, columns=fp_cols)], axis=1)

    # 3. Fit Full-Dataset Tree Stacking Ensemble (XGB + LGBM + ET -> Ridge) + Full Calibrated CQR
    print("Fitting full-dataset Stacking Ensemble (XGB+LGBM+ET -> Ridge)...", flush=True)
    full_stack = StackingRegressor(
        estimators=[
            ("xgb", XGBRegressor(n_estimators=800, learning_rate=0.035, max_depth=6, subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1)),
            ("lgb", LGBMRegressor(n_estimators=800, learning_rate=0.035, num_leaves=31, subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1)),
            ("et", ExtraTreesRegressor(n_estimators=200, max_features=0.35, random_state=42, n_jobs=-1)),
        ],
        final_estimator=Ridge(alpha=10.0),
        cv=5,
        n_jobs=1,
    )
    full_stack.fit(X_hyb_all, y)

    print("Calibrating full-dataset CQR (90% CI)...", flush=True)
    idx_all = np.arange(n_polymers)
    cqr_full = run_cqr_leak_free(X_f3_tri_pn, pd.DataFrame(X_fp_arr, columns=fp_cols), y, idx_all, idx_all[:1], alpha=0.10, seed=101)

    # 4. Predict & Pareto-Rank Novel Virtual Library
    v_pred = full_stack.predict(X_vhyb)
    X_vf3_cqr = pd.concat([X_vf2.reset_index(drop=True), X_vpn.reset_index(drop=True)], axis=1)
    X_vf3_cqr = X_vf3_cqr[cqr_full["prop_cols"]].fillna(cqr_full["prop_medians"]).fillna(0.0)
    X_vhyb_cqr = pd.concat([X_vf3_cqr.reset_index(drop=True), pd.DataFrame(X_vfp_arr, columns=fp_cols)], axis=1)
    v_low = cqr_full["q_low_model"].predict(X_vhyb_cqr) - cqr_full["q_hat"]
    v_high = cqr_full["q_high_model"].predict(X_vhyb_cqr) + cqr_full["q_hat"]
    v_low_c = np.minimum(v_low, v_high)
    v_high_c = np.maximum(v_low, v_high)
    v_width = v_high_c - v_low_c

    df_virt["Pred_Tg_K"] = v_pred
    df_virt["CQR_Low_K"] = v_low_c
    df_virt["CQR_High_K"] = v_high_c
    df_virt["CQR_HalfWidth_K"] = v_width / 2.0
    df_virt["Max_Tanimoto"] = v_sim

    in_domain = (df_virt["Max_Tanimoto"] >= 0.45) & (df_virt["CQR_HalfWidth_K"] <= 80.0)
    df_virt["In_Domain"] = in_domain
    df_virt["Is_Pareto"] = False
    if in_domain.sum() > 0:
        pareto_flags = compute_pareto_front(df_virt[in_domain], tg_col="Pred_Tg_K", sa_col="SA_Score")
        df_virt.loc[in_domain, "Is_Pareto"] = pareto_flags

    df_virt.to_csv(RES_DIR / "virtual_screening_all.csv", index=False)
    pareto_df = df_virt[df_virt["Is_Pareto"]].sort_values("Pred_Tg_K", ascending=False).reset_index(drop=True)
    pareto_df.to_csv(RES_DIR / "virtual_pareto_candidates.csv", index=False)

    high_tg_easy = (
        df_virt[df_virt["In_Domain"] & (df_virt["Pred_Tg_K"] >= 550.0) & (df_virt["SA_Score"] <= 3.2)]
        .sort_values(["Pred_Tg_K", "SA_Score"], ascending=[False, True])
        .reset_index(drop=True)
    )
    high_tg_easy.to_csv(RES_DIR / "virtual_top_candidates.csv", index=False)

    print(f"In-domain virtual candidates: {int(in_domain.sum())} / {len(df_virt)}", flush=True)
    print(f"Pareto-optimal candidates: {len(pareto_df)}", flush=True)
    print(f"High-Tg (>=550 K) & Easy-Synthesis (SA<=3.2) In-Domain hits: {len(high_tg_easy)}", flush=True)
    print("\nTop 10 Pareto-Optimal Novel Candidates:", flush=True)
    print(pareto_df[["Design_Class", "Block_A", "Block_B", "Pred_Tg_K", "CQR_HalfWidth_K", "SA_Score", "Max_Tanimoto"]].head(10).to_string(index=False), flush=True)

    # 5. Save Master Summary JSON
    rho_uq, p_uq = spearmanr(te_rand_df["CQR_Width"], te_rand_df["AbsError"])
    rho_sim, p_sim = spearmanr(te_rand_df["Max_Tanimoto"], te_rand_df["AbsError"])
    interp_row = ablation_df[(ablation_df["FeatureSet"] == "F_Interp_46_Compact") & (ablation_df["Model"] == "XGBoost")].iloc[0]

    master_summary = {
        "raw_total": 7174,
        "curated_linear_polymers": int(n_polymers),
        "unique_scaffolds": int(df["scaffold"].nunique()),
        "tg_min_K": float(df["Tg"].min()),
        "tg_max_K": float(df["Tg"].max()),
        "tg_mean_K": float(df["Tg"].mean()),
        "tg_median_K": float(df["Tg"].median()),
        "best_model": str(bench_df.iloc[0]["Model"]),
        "best_random_metrics": {
            "R2": float(bench_df.iloc[0]["Random_Test_R2"]),
            "RMSE": float(bench_df.iloc[0]["Random_Test_RMSE"]),
            "MAE": float(bench_df.iloc[0]["Random_Test_MAE"]),
        },
        "best_scaffold_metrics": {
            "R2": float(bench_df.iloc[0]["Scaffold_Test_R2"]),
            "RMSE": float(bench_df.iloc[0]["Scaffold_Test_RMSE"]),
            "MAE": float(bench_df.iloc[0]["Scaffold_Test_MAE"]),
        },
        "oof_hybrid_xgb_metrics": json.loads((RES_DIR / "master_summary.json").read_text(encoding="utf-8"))["oof_hybrid_xgb_metrics"],
        "commercial_mae_K": float(comm_df["AbsError_K"].mean()),
        "interpretable_46_metrics": {
            "R2": float(interp_row["Test_R2"]),
            "RMSE": float(interp_row["Test_RMSE"]),
            "MAE": float(interp_row["Test_MAE"]),
        },
        "cqr_90": {
            "empirical_coverage": float(te_rand_df["Covered_90"].mean()),
            "mean_width_K": float(te_rand_df["CQR_Width"].mean()),
            "median_width_K": float(te_rand_df["CQR_Width"].median()),
            "spearman_width_error": float(rho_uq),
            "spearman_width_error_p": float(p_uq),
            "spearman_tanimoto_error": float(rho_sim),
            "spearman_tanimoto_error_p": float(p_sim),
        },
        "virtual_screening": {
            "total_novel_generated": int(len(df_virt)),
            "in_domain_count": int(in_domain.sum()),
            "pareto_count": int(len(pareto_df)),
            "high_tg_easy_sa_count": int(len(high_tg_easy)),
        },
    }
    with open(RES_DIR / "master_summary.json", "w", encoding="utf-8") as f:
        json.dump(master_summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== VIRTUAL SCREENING COMPLETED IN {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
