"""Group-disjoint 5-fold GroupKFold scaffold benchmark (zero scaffold overlap across all five balanced folds).

Reproduces results_sci/scaffold_group_cv.json directly from results_sci/curated_dataset.csv.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.featurizer import (  # noqa: E402
    build_oligomer,
    clean_feature_matrix,
    extract_fingerprints,
    extract_rdkit_parallel,
)
from src.run_experiments import metrics_dict  # noqa: E402

RES_DIR = BASE_DIR / "results_sci"


def main():
    df = pd.read_csv(RES_DIR / "curated_dataset.csv")
    smiles_list = df["canon_smiles"].tolist()
    y = df["Tg"].values
    scaffolds = df["scaffold"].values
    idx_all = np.arange(len(df))

    print("=== Extracting F5_Hybrid features for 5-Fold GroupKFold Scaffold CV ===", flush=True)
    X_f2_tri, X_pn_tri = extract_rdkit_parallel(smiles_list, as_trimer=True, n_units=3, n_jobs=4)
    X_f3_tri_pn = pd.concat([X_f2_tri.reset_index(drop=True), X_pn_tri.reset_index(drop=True)], axis=1)
    trimers = [build_oligomer(s, n_units=3, cap=True) for s in smiles_list]
    X_fp_arr, _ = extract_fingerprints(trimers, n_bits=1024, radius=2)

    gkf = GroupKFold(n_splits=5)
    gkf_rows = {"XGBoost": [], "LightGBM": [], "Stacking-Tree": []}

    for fold_i, (g_tr_idx, g_va_idx) in enumerate(gkf.split(idx_all, y, groups=scaffolds), 1):
        assert len(set(scaffolds[g_tr_idx]) & set(scaffolds[g_va_idx])) == 0
        Xg_tr, [Xg_va], _ = clean_feature_matrix(X_f3_tri_pn.iloc[g_tr_idx], [X_f3_tri_pn.iloc[g_va_idx]])
        Xhg_tr = np.hstack([Xg_tr.values, X_fp_arr[g_tr_idx]]).astype(np.float32)
        Xhg_va = np.hstack([Xg_va.values, X_fp_arr[g_va_idx]]).astype(np.float32)

        models = [
            (
                "XGBoost",
                XGBRegressor(
                    n_estimators=800, learning_rate=0.035, max_depth=6,
                    subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1,
                ),
            ),
            (
                "LightGBM",
                LGBMRegressor(
                    n_estimators=800, learning_rate=0.035, num_leaves=31,
                    subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1,
                ),
            ),
            (
                "Stacking-Tree",
                StackingRegressor(
                    estimators=[
                        ("xgb", XGBRegressor(n_estimators=800, learning_rate=0.035, max_depth=6, subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1)),
                        ("lgb", LGBMRegressor(n_estimators=800, learning_rate=0.035, num_leaves=31, subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1)),
                        ("et", ExtraTreesRegressor(n_estimators=200, max_features=0.35, random_state=42, n_jobs=-1)),
                    ],
                    final_estimator=Ridge(alpha=10.0),
                    cv=5,
                    n_jobs=1,
                ),
            ),
        ]

        for name, mdl in models:
            mdl.fit(Xhg_tr, y[g_tr_idx])
            gkf_rows[name].append(metrics_dict(y[g_va_idx], mdl.predict(Xhg_va)))

        print(
            f"  Fold {fold_i}/5 | XGB R2={gkf_rows['XGBoost'][-1]['R2']:.4f} | "
            f"LGBM R2={gkf_rows['LightGBM'][-1]['R2']:.4f} | "
            f"Stacking-Tree R2={gkf_rows['Stacking-Tree'][-1]['R2']:.4f}",
            flush=True,
        )

    gkf_summary = {}
    for name, lst in gkf_rows.items():
        gkf_summary[name] = {
            "R2_mean": float(np.mean([d["R2"] for d in lst])),
            "R2_std": float(np.std([d["R2"] for d in lst])),
            "RMSE_mean": float(np.mean([d["RMSE"] for d in lst])),
            "RMSE_std": float(np.std([d["RMSE"] for d in lst])),
            "MAE_mean": float(np.mean([d["MAE"] for d in lst])),
            "MAE_std": float(np.std([d["MAE"] for d in lst])),
        }

    out_path = RES_DIR / "scaffold_group_cv.json"
    out_path.write_text(json.dumps(gkf_summary, indent=2), encoding="utf-8")
    print("\nSaved 5-Fold GroupKFold Scaffold Summary to", out_path)
    print(json.dumps(gkf_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
