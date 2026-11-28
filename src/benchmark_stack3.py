import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.featurizer import build_oligomer, clean_feature_matrix, extract_fingerprints, extract_rdkit_parallel
from src.run_experiments import make_scaffold_split, metrics_dict

RES_DIR = BASE_DIR / "results_sci"


def make_stack3():
    return StackingRegressor(
        estimators=[
            ("xgb", XGBRegressor(n_estimators=800, learning_rate=0.035, max_depth=6, subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1)),
            ("lgb", LGBMRegressor(n_estimators=800, learning_rate=0.035, num_leaves=31, subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1)),
            ("et", ExtraTreesRegressor(n_estimators=200, max_features=0.35, random_state=42, n_jobs=-1)),
        ],
        final_estimator=Ridge(alpha=10.0),
        cv=5,
        n_jobs=-1,
    )


def main():
    df = pd.read_csv(RES_DIR / "curated_dataset.csv")
    par = pd.read_csv(RES_DIR / "virtual_pareto_candidates.csv")
    print(f"Exact curated Tg stats (N={len(df)}): mean={df['Tg'].mean():.4f}, std={df['Tg'].std():.4f}, median={df['Tg'].median():.4f}", flush=True)
    print(f"Pareto count={len(par)}, Pareto >=550K count={int((par['Pred_Tg_K'] >= 550).sum())}, "
          f"Tg range=[{par['Pred_Tg_K'].min():.1f}, {par['Pred_Tg_K'].max():.1f}], "
          f"SA range=[{par['SA_Score'].min():.2f}, {par['SA_Score'].max():.2f}]", flush=True)

    smiles = df["canon_smiles"].tolist()
    y = df["Tg"].values
    trimers = [build_oligomer(s, n_units=3, cap=True) for s in smiles]
    X_fp, _ = extract_fingerprints(trimers, n_bits=1024, radius=2)
    fp_cols = [f"ECFP_{i}" for i in range(1024)] + [f"MACCS_{i}" for i in range(167)]
    X_fp_df = pd.DataFrame(X_fp, columns=fp_cols)
    X_f2, X_pn = extract_rdkit_parallel(smiles, as_trimer=True, n_units=3)
    X_f3 = pd.concat([X_f2.reset_index(drop=True), X_pn.reset_index(drop=True)], axis=1)

    idx = np.arange(len(df))
    tr_r, te_r = train_test_split(idx, test_size=0.2, random_state=42)
    tr_s, te_s = make_scaffold_split(df["scaffold"], test_size=0.2, seed=42)

    Xf3_tr_r, [Xf3_te_r], _ = clean_feature_matrix(X_f3.iloc[tr_r], [X_f3.iloc[te_r]])
    X_tr_r = pd.concat([Xf3_tr_r.reset_index(drop=True), X_fp_df.iloc[tr_r].reset_index(drop=True)], axis=1)
    X_te_r = pd.concat([Xf3_te_r.reset_index(drop=True), X_fp_df.iloc[te_r].reset_index(drop=True)], axis=1)

    Xf3_tr_s, [Xf3_te_s], _ = clean_feature_matrix(X_f3.iloc[tr_s], [X_f3.iloc[te_s]])
    X_tr_s = pd.concat([Xf3_tr_s.reset_index(drop=True), X_fp_df.iloc[tr_s].reset_index(drop=True)], axis=1)
    X_te_s = pd.concat([Xf3_te_s.reset_index(drop=True), X_fp_df.iloc[te_s].reset_index(drop=True)], axis=1)

    m_r = make_stack3()
    m_r.fit(X_tr_r, y[tr_r])
    mr_tr = metrics_dict(y[tr_r], m_r.predict(X_tr_r))
    mr_te = metrics_dict(y[te_r], m_r.predict(X_te_r))

    m_s = make_stack3()
    m_s.fit(X_tr_s, y[tr_s])
    ms_te = metrics_dict(y[te_s], m_s.predict(X_te_s))

    out = {
        "Model": "Stacking-Tree (XGB+LGBM+ET)",
        "Random_Train_R2": mr_tr["R2"],
        "Random_Test_R2": mr_te["R2"],
        "Random_Test_RMSE": mr_te["RMSE"],
        "Random_Test_MAE": mr_te["MAE"],
        "Scaffold_Test_R2": ms_te["R2"],
        "Scaffold_Test_RMSE": ms_te["RMSE"],
        "Scaffold_Test_MAE": ms_te["MAE"],
    }
    print("Stacking-Tree result:", json.dumps(out, indent=2), flush=True)
    with open(RES_DIR / "stacking_tree_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
