import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from rdkit import Chem, DataStructs
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.featurizer import (  # noqa: E402
    build_interpretable_from_full,
    build_oligomer,
    canonicalize_psmiles,
    cap_psmiles,
    classify_polymer_family,
    clean_feature_matrix,
    compute_sa_score,
    extract_fingerprints,
    extract_rdkit_parallel,
    get_murcko_scaffold,
)
from src.virtual_screening import compute_pareto_front, generate_novel_library  # noqa: E402

warnings.filterwarnings("ignore")

DATA_PATH = BASE_DIR / "data" / "tg_raw.csv"
RES_DIR = BASE_DIR / "results_sci"
RES_DIR.mkdir(exist_ok=True)


def metrics_dict(y_true, y_pred):
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def make_scaffold_split(scaffolds: pd.Series, test_size: float = 0.2, seed: int = 42):
    """Deterministic Bemis-Murcko scaffold split ensuring zero scaffold leakage into test."""
    rng = np.random.RandomState(seed)
    scaf_to_idxs = {}
    for idx, scaf in enumerate(scaffolds):
        scaf_to_idxs.setdefault(scaf, []).append(idx)

    groups = list(scaf_to_idxs.values())
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)

    n_total = len(scaffolds)
    target_train = int((1.0 - test_size) * n_total)

    train_idx, test_idx = [], []
    for g in groups:
        if len(train_idx) + len(g) <= target_train:
            train_idx.extend(g)
        else:
            test_idx.extend(g)
    return np.array(train_idx), np.array(test_idx)


def compute_max_tanimoto(query_fps, ref_fps) -> np.ndarray:
    max_sims = np.zeros(len(query_fps), dtype=np.float32)
    for i, qfp in enumerate(query_fps):
        sims = DataStructs.BulkTanimotoSimilarity(qfp, ref_fps)
        max_sims[i] = max(sims) if sims else 0.0
    return max_sims


def run_cqr(X_prop, y_prop, X_cal, y_cal, X_te, y_te, alpha=0.10, seed=42):
    """Conformalized Quantile Regression (Romano et al., NeurIPS 2019) for calibrated 90% CIs."""
    q_low_model = LGBMRegressor(
        objective="quantile",
        alpha=alpha / 2.0,
        n_estimators=600,
        learning_rate=0.04,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.7,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    q_high_model = LGBMRegressor(
        objective="quantile",
        alpha=1.0 - alpha / 2.0,
        n_estimators=600,
        learning_rate=0.04,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.7,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    q_low_model.fit(X_prop, y_prop)
    q_high_model.fit(X_prop, y_prop)

    cal_low = q_low_model.predict(X_cal)
    cal_high = q_high_model.predict(X_cal)
    scores = np.maximum(cal_low - y_cal, y_cal - cal_high)
    n_cal = len(y_cal)
    k = int(np.ceil((1.0 - alpha) * (n_cal + 1)))
    k = min(max(k, 1), n_cal)
    q_hat = float(np.sort(scores)[k - 1])

    te_low = q_low_model.predict(X_te) - q_hat
    te_high = q_high_model.predict(X_te) + q_hat
    te_low_c = np.minimum(te_low, te_high)
    te_high_c = np.maximum(te_low, te_high)
    coverage = float(np.mean((y_te >= te_low_c) & (y_te <= te_high_c)))
    widths = te_high_c - te_low_c
    return {
        "q_low_model": q_low_model,
        "q_high_model": q_high_model,
        "q_hat": q_hat,
        "te_low": te_low_c,
        "te_high": te_high_c,
        "te_width": widths,
        "coverage": coverage,
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
    }


def run_cqr_leak_free(X_f3_raw, X_fp_raw, y_all, tr_idx, te_idx, alpha=0.10, seed=42):
    """Split tr_idx into proper-training and calibration BEFORE fitting preprocessing."""
    prop_idx, cal_idx = train_test_split(tr_idx, test_size=0.2, random_state=seed)
    X_f3_prop, [X_f3_cal, X_f3_te], f3_cols = clean_feature_matrix(
        X_f3_raw.iloc[prop_idx], [X_f3_raw.iloc[cal_idx], X_f3_raw.iloc[te_idx]]
    )
    X_prop = pd.concat([X_f3_prop.reset_index(drop=True), X_fp_raw.iloc[prop_idx].reset_index(drop=True)], axis=1)
    X_cal = pd.concat([X_f3_cal.reset_index(drop=True), X_fp_raw.iloc[cal_idx].reset_index(drop=True)], axis=1)
    X_te = pd.concat([X_f3_te.reset_index(drop=True), X_fp_raw.iloc[te_idx].reset_index(drop=True)], axis=1)
    res = run_cqr(X_prop, y_all[prop_idx], X_cal, y_all[cal_idx], X_te, y_all[te_idx], alpha=alpha, seed=seed)
    res["prop_medians"] = X_f3_raw.iloc[prop_idx][f3_cols].median(numeric_only=True)
    res["prop_cols"] = f3_cols
    return res


def main():
    t0 = time.time()
    print("=== [1/6] Loading & Curating Linear Homopolymer Dataset ===", flush=True)
    df_raw = pd.read_csv(DATA_PATH)
    raw_total = len(df_raw)
    df = df_raw[["SMILES", "Tg"]].dropna().copy()
    df["Tg"] = pd.to_numeric(df["Tg"], errors="coerce")
    df = df.dropna(subset=["Tg"])
    df = df[(df["Tg"] >= 50) & (df["Tg"] <= 1000)].copy()

    df = df[df["SMILES"].apply(lambda s: str(s).count("*") == 2)].copy()
    df["canon_smiles"] = df["SMILES"].apply(canonicalize_psmiles)
    df = df.dropna(subset=["canon_smiles"])
    df = df.groupby("canon_smiles", as_index=False)["Tg"].mean().reset_index(drop=True)
    n_polymers = len(df)
    print(f"Raw: {raw_total} -> Curated Linear Homopolymers: {n_polymers}", flush=True)

    smiles_list = df["canon_smiles"].tolist()
    monos = [Chem.MolFromSmiles(s) for s in smiles_list]
    monos_capped = [cap_psmiles(m) for m in monos]
    trimers = [build_oligomer(s, n_units=3, cap=True) for s in smiles_list]

    df["family"] = [classify_polymer_family(m, s) for m, s in zip(trimers, smiles_list)]
    df["scaffold"] = [get_murcko_scaffold(m, s) for m, s in zip(trimers, smiles_list)]
    df["sa_score"] = [compute_sa_score(m) for m in monos_capped]
    df.to_csv(RES_DIR / "curated_dataset.csv", index=False)

    fam_stats = (
        df.groupby("family")["Tg"]
        .agg(["count", "mean", "std", "median", "min", "max"])
        .sort_values("count", ascending=False)
        .reset_index()
    )
    fam_stats.to_csv(RES_DIR / "family_stats.csv", index=False)
    print(fam_stats[["family", "count", "mean", "std"]].to_string(index=False), flush=True)

    print("\n=== [2/6] Parallel Multi-Level Feature Extraction ===", flush=True)
    t1 = time.time()
    X_f1_mono, _ = extract_rdkit_parallel(smiles_list, as_trimer=False, n_units=1)
    print(f"  Monomer RDKit 2D extracted ({X_f1_mono.shape[1]} dims) in {time.time() - t1:.1f}s", flush=True)

    t2 = time.time()
    X_f2_tri, X_pn_tri = extract_rdkit_parallel(smiles_list, as_trimer=True, n_units=3)
    X_f3_tri_pn = pd.concat([X_f2_tri.reset_index(drop=True), X_pn_tri.reset_index(drop=True)], axis=1)
    X_interp_raw = build_interpretable_from_full(X_f2_tri, X_pn_tri, n_repeat=3.0)
    print(f"  Trimer RDKit 2D + PolyNorm extracted ({X_f3_tri_pn.shape[1]} dims) in {time.time() - t2:.1f}s", flush=True)

    t3 = time.time()
    X_fp_arr, fps_rdkit = extract_fingerprints(trimers, n_bits=1024, radius=2)
    fp_cols = [f"ECFP_{i}" for i in range(1024)] + [f"MACCS_{i}" for i in range(167)]
    X_f4_fp = pd.DataFrame(X_fp_arr, columns=fp_cols)
    print(f"  Fingerprints (ECFP4 + MACCS: {X_f4_fp.shape[1]} dims) extracted in {time.time() - t3:.1f}s", flush=True)

    y = df["Tg"].values
    idx_all = np.arange(n_polymers)
    tr_rand, te_rand = train_test_split(idx_all, test_size=0.2, random_state=42)
    tr_scaf, te_scaf = make_scaffold_split(df["scaffold"], test_size=0.2, seed=42)
    print(f"Random split: train={len(tr_rand)}, test={len(te_rand)}", flush=True)
    print(f"Scaffold split: train={len(tr_scaf)}, test={len(te_scaf)} "
          f"(train scaffolds={df.iloc[tr_scaf]['scaffold'].nunique()}, test scaffolds={df.iloc[te_scaf]['scaffold'].nunique()})", flush=True)

    X_f1_tr, [X_f1_te], _ = clean_feature_matrix(X_f1_mono.iloc[tr_rand], [X_f1_mono.iloc[te_rand]])
    X_f2_tr, [X_f2_te], _ = clean_feature_matrix(X_f2_tri.iloc[tr_rand], [X_f2_tri.iloc[te_rand]])
    X_f3_tr, [X_f3_te], _ = clean_feature_matrix(X_f3_tri_pn.iloc[tr_rand], [X_f3_tri_pn.iloc[te_rand]])
    X_int_tr, [X_int_te], int_cols = clean_feature_matrix(X_interp_raw.iloc[tr_rand], [X_interp_raw.iloc[te_rand]])

    X_hyb_tr = pd.concat([X_f3_tr.reset_index(drop=True), X_f4_fp.iloc[tr_rand].reset_index(drop=True)], axis=1)
    X_hyb_te = pd.concat([X_f3_te.reset_index(drop=True), X_f4_fp.iloc[te_rand].reset_index(drop=True)], axis=1)

    X_f3_tr_s, [X_f3_te_s], _ = clean_feature_matrix(X_f3_tri_pn.iloc[tr_scaf], [X_f3_tri_pn.iloc[te_scaf]])
    X_hyb_tr_s = pd.concat([X_f3_tr_s.reset_index(drop=True), X_f4_fp.iloc[tr_scaf].reset_index(drop=True)], axis=1)
    X_hyb_te_s = pd.concat([X_f3_te_s.reset_index(drop=True), X_f4_fp.iloc[te_scaf].reset_index(drop=True)], axis=1)

    print("\n=== [3/6] Feature Representation Ablation Study (Random Split) ===", flush=True)
    ablation_sets = {
        "F1_RawMonomer_RDKit": (X_f1_mono, None, X_f1_tr, X_f1_te),
        "F2_Trimer_RDKit": (X_f2_tri, None, X_f2_tr, X_f2_te),
        "F3_Trimer_RDKit_PolyNorm": (X_f3_tri_pn, None, X_f3_tr, X_f3_te),
        "F4_Trimer_Fingerprints": (None, X_f4_fp, X_f4_fp.iloc[tr_rand].reset_index(drop=True), X_f4_fp.iloc[te_rand].reset_index(drop=True)),
        "F5_Hybrid_Trimer_PN_FP": (X_f3_tri_pn, X_f4_fp, X_hyb_tr, X_hyb_te),
        "F_Interp_46_Compact": (X_interp_raw, None, X_int_tr, X_int_te),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    ablation_rows = []
    for fname, (X_raw_cont, X_raw_fp, Xtr, Xte) in ablation_sets.items():
        for mname, model_fn in [
            ("LightGBM", lambda: LGBMRegressor(n_estimators=700, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=-1, verbose=-1)),
            ("XGBoost", lambda: XGBRegressor(n_estimators=700, learning_rate=0.04, max_depth=6, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=-1)),
        ]:
            cv_scores = []
            for f_tr_loc, f_va_loc in kf.split(tr_rand):
                f_tr_idx, f_va_idx = tr_rand[f_tr_loc], tr_rand[f_va_loc]
                if X_raw_cont is not None:
                    Xf_tr, [Xf_va], _ = clean_feature_matrix(X_raw_cont.iloc[f_tr_idx], [X_raw_cont.iloc[f_va_idx]])
                    if X_raw_fp is not None:
                        Xf_tr = pd.concat([Xf_tr.reset_index(drop=True), X_raw_fp.iloc[f_tr_idx].reset_index(drop=True)], axis=1)
                        Xf_va = pd.concat([Xf_va.reset_index(drop=True), X_raw_fp.iloc[f_va_idx].reset_index(drop=True)], axis=1)
                else:
                    Xf_tr = X_raw_fp.iloc[f_tr_idx].reset_index(drop=True)
                    Xf_va = X_raw_fp.iloc[f_va_idx].reset_index(drop=True)
                m_cv = model_fn()
                m_cv.fit(Xf_tr, y[f_tr_idx])
                cv_scores.append(float(r2_score(y[f_va_idx], m_cv.predict(Xf_va))))

            model = model_fn()
            model.fit(Xtr, y[tr_rand])
            pred = model.predict(Xte)
            m = metrics_dict(y[te_rand], pred)
            row = {
                "FeatureSet": fname,
                "Dim": int(Xtr.shape[1]),
                "Model": mname,
                "CV_R2_Mean": float(np.mean(cv_scores)),
                "CV_R2_Std": float(np.std(cv_scores)),
                "Test_R2": m["R2"],
                "Test_RMSE": m["RMSE"],
                "Test_MAE": m["MAE"],
            }
            ablation_rows.append(row)
            print(f"  {fname:26s} | {mname:8s} | dim={Xtr.shape[1]:4d} | CV R2={row['CV_R2_Mean']:.4f} | Test R2={m['R2']:.4f} | RMSE={m['RMSE']:.2f} K | MAE={m['MAE']:.2f} K", flush=True)

    pd.DataFrame(ablation_rows).to_csv(RES_DIR / "ablation_results.csv", index=False)

    print("\n=== [4/6] 8-Model Benchmark: Random Split vs. Bemis-Murcko Scaffold Split ===", flush=True)
    def build_model_suite():
        xgb = XGBRegressor(n_estimators=800, learning_rate=0.035, max_depth=6, subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1)
        lgb = LGBMRegressor(n_estimators=800, learning_rate=0.035, num_leaves=31, subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1)
        et = ExtraTreesRegressor(n_estimators=250, max_features=0.35, random_state=42, n_jobs=-1)
        rf = RandomForestRegressor(n_estimators=250, max_features=0.30, random_state=42, n_jobs=-1)
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=500.0))
        svr = make_pipeline(StandardScaler(), SVR(C=150.0, epsilon=5.0))
        mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1.0, max_iter=250, early_stopping=True, random_state=42))
        stack = StackingRegressor(
            estimators=[
                ("xgb", XGBRegressor(n_estimators=800, learning_rate=0.035, max_depth=6, subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1)),
                ("lgb", LGBMRegressor(n_estimators=800, learning_rate=0.035, num_leaves=31, subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1)),
                ("et", ExtraTreesRegressor(n_estimators=200, max_features=0.35, random_state=42, n_jobs=-1)),
                ("mlp", make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1.0, max_iter=200, early_stopping=True, random_state=42))),
            ],
            final_estimator=Ridge(alpha=10.0),
            cv=5,
            n_jobs=-1,
        )
        return {
            "Ridge": ridge,
            "SVR": svr,
            "MLP": mlp,
            "RandomForest": rf,
            "ExtraTrees": et,
            "LightGBM": lgb,
            "XGBoost": xgb,
            "Stacking": stack,
        }

    bench_rows = []
    rand_preds = {}
    scaf_preds = {}
    rand_models = build_model_suite()
    scaf_models = build_model_suite()

    for mname in rand_models:
        tm = time.time()
        m_r = rand_models[mname]
        m_r.fit(X_hyb_tr, y[tr_rand])
        pr_tr = m_r.predict(X_hyb_tr)
        pr_te = m_r.predict(X_hyb_te)
        rand_preds[mname] = pr_te
        mr_tr = metrics_dict(y[tr_rand], pr_tr)
        mr_te = metrics_dict(y[te_rand], pr_te)

        m_s = scaf_models[mname]
        m_s.fit(X_hyb_tr_s, y[tr_scaf])
        ps_te = m_s.predict(X_hyb_te_s)
        scaf_preds[mname] = ps_te
        ms_te = metrics_dict(y[te_scaf], ps_te)

        row = {
            "Model": mname,
            "Random_Train_R2": mr_tr["R2"],
            "Random_Test_R2": mr_te["R2"],
            "Random_Test_RMSE": mr_te["RMSE"],
            "Random_Test_MAE": mr_te["MAE"],
            "Scaffold_Test_R2": ms_te["R2"],
            "Scaffold_Test_RMSE": ms_te["RMSE"],
            "Scaffold_Test_MAE": ms_te["MAE"],
        }
        bench_rows.append(row)
        print(f"  {mname:12s} ({time.time()-tm:4.1f}s) | Rand R2={mr_te['R2']:.4f} (RMSE={mr_te['RMSE']:.2f}, MAE={mr_te['MAE']:.2f}) | "
              f"Scaf R2={ms_te['R2']:.4f} (RMSE={ms_te['RMSE']:.2f}, MAE={ms_te['MAE']:.2f})", flush=True)

    bench_df = pd.DataFrame(bench_rows).sort_values("Random_Test_R2", ascending=False)
    bench_df.to_csv(RES_DIR / "model_benchmark.csv", index=False)

    best_model_name = bench_df.iloc[0]["Model"]
    best_rand_pred = rand_preds[best_model_name]
    best_scaf_pred = scaf_preds[best_model_name]
    print(f"Best Hybrid Model: {best_model_name}", flush=True)

    te_rand_df = df.iloc[te_rand].copy().reset_index(drop=True)
    te_rand_df["Pred_Tg"] = best_rand_pred
    te_rand_df["AbsError"] = np.abs(te_rand_df["Tg"] - te_rand_df["Pred_Tg"])
    te_rand_df["Residual"] = te_rand_df["Pred_Tg"] - te_rand_df["Tg"]

    te_scaf_df = df.iloc[te_scaf].copy().reset_index(drop=True)
    te_scaf_df["Pred_Tg"] = best_scaf_pred
    te_scaf_df["AbsError"] = np.abs(te_scaf_df["Tg"] - te_scaf_df["Pred_Tg"])
    te_scaf_df["Residual"] = te_scaf_df["Pred_Tg"] - te_scaf_df["Tg"]
    te_scaf_df.to_csv(RES_DIR / "test_predictions_scaffold.csv", index=False)

    fam_perf = []
    for fam, g in te_rand_df.groupby("family"):
        if len(g) >= 10:
            fm = metrics_dict(g["Tg"], g["Pred_Tg"])
            fam_perf.append({"Family": fam, "N_Test": len(g), "R2": fm["R2"], "RMSE": fm["RMSE"], "MAE": fm["MAE"]})
    pd.DataFrame(fam_perf).sort_values("N_Test", ascending=False).to_csv(RES_DIR / "family_performance.csv", index=False)

    print("\n=== [5/6] Conformalized Quantile Regression (CQR) & Applicability Domain ===", flush=True)
    cqr_res = run_cqr_leak_free(X_f3_tri_pn, X_f4_fp, y, tr_rand, te_rand, alpha=0.10, seed=42)
    te_rand_df["CQR_Low"] = cqr_res["te_low"]
    te_rand_df["CQR_High"] = cqr_res["te_high"]
    te_rand_df["CQR_Width"] = cqr_res["te_width"]
    te_rand_df["CQR_HalfWidth"] = cqr_res["te_width"] / 2.0
    te_rand_df["Covered_90"] = (te_rand_df["Tg"] >= te_rand_df["CQR_Low"]) & (te_rand_df["Tg"] <= te_rand_df["CQR_High"])

    tr_fps = [fps_rdkit[i] for i in tr_rand]
    te_fps = [fps_rdkit[i] for i in te_rand]
    te_rand_df["Max_Tanimoto"] = compute_max_tanimoto(te_fps, tr_fps)
    te_rand_df.to_csv(RES_DIR / "test_predictions_random_uq.csv", index=False)

    rho_uq, p_uq = spearmanr(te_rand_df["CQR_Width"], te_rand_df["AbsError"])
    rho_sim, p_sim = spearmanr(te_rand_df["Max_Tanimoto"], te_rand_df["AbsError"])
    print(f"CQR 90% Target -> Empirical Coverage: {cqr_res['coverage']*100:.2f}%, Mean Width: {cqr_res['mean_width']:.2f} K, q_hat={cqr_res['q_hat']:.2f} K", flush=True)
    print(f"Uncertainty-Error Spearman rho: {rho_uq:.4f} (p={p_uq:.2e})", flush=True)
    print(f"Tanimoto-Error Spearman rho:    {rho_sim:.4f} (p={p_sim:.2e})", flush=True)

    te_rand_df["UQ_Quartile"] = pd.qcut(te_rand_df["CQR_Width"], 4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])
    uq_q = te_rand_df.groupby("UQ_Quartile", observed=False).agg(
        N=("AbsError", "count"),
        Mean_Width=("CQR_Width", "mean"),
        MAE=("AbsError", "mean"),
        RMSE=("Residual", lambda r: float(np.sqrt(np.mean(r**2)))),
        Coverage=("Covered_90", "mean"),
    ).reset_index()
    uq_q.to_csv(RES_DIR / "uq_quartiles.csv", index=False)
    print(uq_q.to_string(index=False), flush=True)

    bins = [0.0, 0.4, 0.6, 0.8, 1.01]
    labels = ["<=0.40", "0.40-0.60", "0.60-0.80", ">0.80"]
    te_rand_df["Sim_Bin"] = pd.cut(te_rand_df["Max_Tanimoto"], bins=bins, labels=labels)
    ad_bins = te_rand_df.groupby("Sim_Bin", observed=False).agg(
        N=("AbsError", "count"),
        MAE=("AbsError", "mean"),
        RMSE=("Residual", lambda r: float(np.sqrt(np.mean(r**2)))),
        Mean_Width=("CQR_Width", "mean"),
    ).reset_index()
    ad_bins.to_csv(RES_DIR / "ad_similarity_bins.csv", index=False)
    print(ad_bins.to_string(index=False), flush=True)

    print("\n=== [6/6] Family-Stratified SHAP & UQ-Guided Virtual Screening ===", flush=True)
    interp_xgb = XGBRegressor(
        n_estimators=700, learning_rate=0.04, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
    )
    interp_xgb.fit(X_int_tr, y[tr_rand])
    interp_pred = interp_xgb.predict(X_int_te)
    interp_metrics = metrics_dict(y[te_rand], interp_pred)
    print(f"Interpretable 46-dim Trimer+PolyNorm XGBoost: Test R2={interp_metrics['R2']:.4f}, RMSE={interp_metrics['RMSE']:.2f} K, MAE={interp_metrics['MAE']:.2f} K", flush=True)

    explainer = shap.TreeExplainer(interp_xgb)
    shap_vals_te = explainer.shap_values(X_int_te)
    np.save(RES_DIR / "shap_values_test.npy", shap_vals_te)
    X_int_te.to_csv(RES_DIR / "X_interp_test.csv", index=False)

    global_shap = pd.DataFrame({
        "Feature": int_cols,
        "MeanAbsSHAP": np.abs(shap_vals_te).mean(axis=0),
        "MeanSignedCorr": [
            float(spearmanr(X_int_te[c], shap_vals_te[:, i])[0]) if X_int_te[c].std() > 0 else 0.0
            for i, c in enumerate(int_cols)
        ],
    }).sort_values("MeanAbsSHAP", ascending=False)
    global_shap.to_csv(RES_DIR / "shap_global_importance.csv", index=False)
    print("Top 10 Global Interpretable SHAP Features:", flush=True)
    print(global_shap.head(10).to_string(index=False), flush=True)

    major_families = [f for f in fam_stats["family"].tolist() if f != "Other_Hetero"][:6]
    top12_feats = global_shap.head(12)["Feature"].tolist()
    top12_idx = [int_cols.index(f) for f in top12_feats]

    fam_shap_rows = {}
    for fam in major_families:
        mask = (te_rand_df["family"] == fam).values
        all_vals = np.abs(shap_vals_te[mask]).mean(axis=0)
        fam_shap_rows[fam] = all_vals[top12_idx] / (all_vals.sum() + 1e-12) * 100.0
    pd.DataFrame(fam_shap_rows, index=top12_feats).to_csv(RES_DIR / "shap_family_heatmap.csv")

    # Out-of-fold Commercial Polymer Benchmark (strictly leak-free per-fold preprocessing)
    commercial_targets = {
        "PE (Polyethylene)": "*C*",
        "PP (Polypropylene)": "*CC(*)C",
        "PIB (Polyisobutylene)": "*CC(*)(C)C",
        "PS (Polystyrene)": "*CC(*)c1ccccc1",
        "PMMA": "*CC(*)(C)C(=O)OC",
        "PVC": "*CC(*)Cl",
        "PET": "*CCOC(=O)c1ccc(C(=O)O*)cc1",
        "PC (Bisphenol-A)": "*Oc1ccc(C(C)(C)c2ccc(OC(=O)*)cc2)cc1",
        "PA6 (Nylon-6)": "*CCCCCC(=O)N*",
        "Kapton-type PI": "*N1C(=O)c2cc3C(=O)N(c4ccc(Oc5ccc(*)cc5)cc4)C(=O)c3cc2C1=O",
    }
    oof_preds = np.zeros(n_polymers, dtype=float)
    for f_tr_idx, f_va_idx in kf.split(idx_all):
        Xf3_f_tr, [Xf3_f_va], _ = clean_feature_matrix(X_f3_tri_pn.iloc[f_tr_idx], [X_f3_tri_pn.iloc[f_va_idx]])
        Xhyb_f_tr = pd.concat([Xf3_f_tr.reset_index(drop=True), X_f4_fp.iloc[f_tr_idx].reset_index(drop=True)], axis=1)
        Xhyb_f_va = pd.concat([Xf3_f_va.reset_index(drop=True), X_f4_fp.iloc[f_va_idx].reset_index(drop=True)], axis=1)
        oof_xgb = XGBRegressor(n_estimators=800, learning_rate=0.035, max_depth=6, subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1)
        oof_xgb.fit(Xhyb_f_tr, y[f_tr_idx])
        oof_preds[f_va_idx] = oof_xgb.predict(Xhyb_f_va)
    oof_metrics = metrics_dict(y, oof_preds)
    print(f"\nFull-Dataset 5-Fold Leak-Free OOF Hybrid XGBoost: R2={oof_metrics['R2']:.4f}, RMSE={oof_metrics['RMSE']:.2f} K, MAE={oof_metrics['MAE']:.2f} K", flush=True)

    X_f3_all, [], f3_all_cols = clean_feature_matrix(X_f3_tri_pn, [])
    X_hyb_all = pd.concat([X_f3_all.reset_index(drop=True), X_f4_fp.reset_index(drop=True)], axis=1)

    full_hybrid_model = StackingRegressor(
        estimators=[
            ("xgb", XGBRegressor(n_estimators=800, learning_rate=0.035, max_depth=6, subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1)),
            ("lgb", LGBMRegressor(n_estimators=800, learning_rate=0.035, num_leaves=31, subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1)),
            ("et", ExtraTreesRegressor(n_estimators=200, max_features=0.35, random_state=42, n_jobs=-1)),
        ],
        final_estimator=Ridge(alpha=10.0),
        cv=5,
        n_jobs=-1,
    )
    full_hybrid_model.fit(X_hyb_all, y)
    cqr_full = run_cqr_leak_free(X_f3_tri_pn, X_f4_fp, y, idx_all, te_rand, alpha=0.10, seed=101)

    canon_to_row = {s: i for i, s in enumerate(df["canon_smiles"])}
    comm_rows = []
    for cname, csmi in commercial_targets.items():
        can = canonicalize_psmiles(csmi)
        if can in canon_to_row:
            ridx = canon_to_row[can]
            comm_rows.append({
                "Polymer": cname,
                "SMILES": can,
                "Exp_Tg_K": float(df.loc[ridx, "Tg"]),
                "OOF_Pred_Tg_K": float(oof_preds[ridx]),
                "Error_K": float(oof_preds[ridx] - df.loc[ridx, "Tg"]),
                "AbsError_K": float(abs(oof_preds[ridx] - df.loc[ridx, "Tg"])),
                "SA_Score": float(df.loc[ridx, "sa_score"]),
                "In_Dataset": True,
            })
        else:
            xf2_c, xpn_c = extract_rdkit_parallel([can], as_trimer=True, n_units=3, n_jobs=1)
            xf3_c = pd.concat([xf2_c, xpn_c], axis=1)[f3_all_cols].fillna(X_f3_all.median()).fillna(0.0)
            tri = build_oligomer(can, n_units=3, cap=True)
            xfp_c, _ = extract_fingerprints([tri], n_bits=1024, radius=2)
            xhyb_c = pd.concat([xf3_c.reset_index(drop=True), pd.DataFrame(xfp_c, columns=fp_cols)], axis=1)
            pr_c = float(full_hybrid_model.predict(xhyb_c)[0])
            lit_tg = {"PET": 348.0, "PC (Bisphenol-A)": 420.0, "PA6 (Nylon-6)": 325.0, "Kapton-type PI": 658.0}.get(cname, np.nan)
            comm_rows.append({
                "Polymer": cname,
                "SMILES": can,
                "Exp_Tg_K": lit_tg,
                "OOF_Pred_Tg_K": pr_c,
                "Error_K": float(pr_c - lit_tg) if np.isfinite(lit_tg) else np.nan,
                "AbsError_K": float(abs(pr_c - lit_tg)) if np.isfinite(lit_tg) else np.nan,
                "SA_Score": compute_sa_score(cap_psmiles(Chem.MolFromSmiles(can))),
                "In_Dataset": False,
            })
    comm_df = pd.DataFrame(comm_rows)
    comm_df.to_csv(RES_DIR / "commercial_polymers.csv", index=False)
    print("\nCommercial Polymer Validation:", flush=True)
    print(comm_df[["Polymer", "Exp_Tg_K", "OOF_Pred_Tg_K", "Error_K", "In_Dataset"]].to_string(index=False), flush=True)

    # --- Virtual Screening ---
    print("\nGenerating strictly novel virtual screening polymer library...", flush=True)
    df_virt = generate_novel_library(set(smiles_list))
    print(f"Generated {len(df_virt)} strictly novel, chemically valid linear polymers!", flush=True)
    print(df_virt["Design_Class"].value_counts().to_dict(), flush=True)

    v_smiles = df_virt["SMILES"].tolist()
    X_vf2, X_vpn = extract_rdkit_parallel(v_smiles, as_trimer=True, n_units=3)
    X_vf3 = pd.concat([X_vf2.reset_index(drop=True), X_vpn.reset_index(drop=True)], axis=1)
    X_vf3 = X_vf3[f3_all_cols].fillna(X_f3_all.median()).fillna(0.0)
    virt_trimers = [build_oligomer(s, n_units=3, cap=True) for s in v_smiles]
    X_vfp, virt_fps = extract_fingerprints(virt_trimers, n_bits=1024, radius=2)
    X_vhyb = pd.concat([X_vf3.reset_index(drop=True), pd.DataFrame(X_vfp, columns=fp_cols)], axis=1)

    v_pred = full_hybrid_model.predict(X_vhyb)
    X_vf3_cqr = pd.concat([X_vf2.reset_index(drop=True), X_vpn.reset_index(drop=True)], axis=1)
    X_vf3_cqr = X_vf3_cqr[cqr_full["prop_cols"]].fillna(cqr_full["prop_medians"]).fillna(0.0)
    X_vhyb_cqr = pd.concat([X_vf3_cqr.reset_index(drop=True), pd.DataFrame(X_vfp, columns=fp_cols)], axis=1)
    v_low = cqr_full["q_low_model"].predict(X_vhyb_cqr) - cqr_full["q_hat"]
    v_high = cqr_full["q_high_model"].predict(X_vhyb_cqr) + cqr_full["q_hat"]
    v_low_c = np.minimum(v_low, v_high)
    v_high_c = np.maximum(v_low, v_high)
    v_width = v_high_c - v_low_c
    v_sim = compute_max_tanimoto(virt_fps, fps_rdkit)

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

    master_summary = {
        "runtime_sec": float(time.time() - t0),
        "raw_total": int(raw_total),
        "curated_linear_polymers": int(n_polymers),
        "unique_scaffolds": int(df["scaffold"].nunique()),
        "tg_min_K": float(df["Tg"].min()),
        "tg_max_K": float(df["Tg"].max()),
        "tg_mean_K": float(df["Tg"].mean()),
        "tg_median_K": float(df["Tg"].median()),
        "best_model": best_model_name,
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
        "oof_hybrid_xgb_metrics": oof_metrics,
        "interpretable_46_metrics": interp_metrics,
        "cqr_90": {
            "empirical_coverage": cqr_res["coverage"],
            "mean_width_K": cqr_res["mean_width"],
            "median_width_K": cqr_res["median_width"],
            "q_hat_K": cqr_res["q_hat"],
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

    print(f"\n=== ALL SCI EXPERIMENTS COMPLETED IN {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
