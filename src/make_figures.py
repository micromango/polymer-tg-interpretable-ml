import json
import sys
import warnings
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from rdkit import Chem
from rdkit.Chem import Draw

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

warnings.filterwarnings("ignore")

RES_DIR = BASE_DIR / "results_sci"
FIG_DIR = BASE_DIR / "figures_sci"
FIG_DIR.mkdir(exist_ok=True)

# Clean journal-style typography & aesthetics (ACS / Elsevier Computational Materials Science)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE_MAIN = ["#1f4e79", "#2e75b6", "#4bacc6", "#f79646", "#c0504d", "#8064a2", "#9bbb59", "#4f81bd"]


def add_panel_label(ax, label, x=-0.12, y=1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top", ha="left")


def fig1_dataset_and_families():
    df = pd.read_csv(RES_DIR / "curated_dataset.csv")
    fam_order = df.groupby("family")["Tg"].median().sort_values(ascending=False).index.tolist()
    fam_counts = df["family"].value_counts().to_dict()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # (a) Histogram + KDE
    ax = axes[0]
    sns.histplot(df["Tg"], bins=45, kde=True, color="#2e75b6", edgecolor="white", alpha=0.82, ax=ax)
    mean_tg, med_tg = df["Tg"].mean(), df["Tg"].median()
    ax.axvline(mean_tg, color="#c0504d", ls="--", lw=1.6, label=f"Mean = {mean_tg:.1f} K")
    ax.axvline(med_tg, color="#2ca02c", ls="-.", lw=1.6, label=f"Median = {med_tg:.1f} K")
    ax.set_xlabel("Compiled Glass Transition Temperature $T_g$ (K)")
    ax.set_ylabel("Polymer Count")
    ax.set_title(f"Compiled $T_g$ Distribution (N = {len(df):,})")
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd")
    add_panel_label(ax, "(a)")

    # (b) Family Box/Violin plot
    ax = axes[1]
    pretty_labels = [f"{f.replace('_', ' ')} (n={fam_counts[f]})" for f in fam_order]
    df["fam_label"] = df["family"].map({f: lbl for f, lbl in zip(fam_order, pretty_labels)})
    sns.boxplot(
        data=df, y="fam_label", x="Tg", order=pretty_labels,
        palette="viridis", width=0.62, fliersize=2.0, linewidth=1.0, ax=ax
    )
    ax.set_xlabel("Compiled $T_g$ (K)")
    ax.set_ylabel("")
    ax.set_title("Polymer Family Stratification (Trimer SMARTS)")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    add_panel_label(ax, "(b)", x=-0.30)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "Fig1_dataset_and_families.png")
    plt.close()


def fig2_ablation_and_models():
    abl = pd.read_csv(RES_DIR / "ablation_results.csv")
    bench = pd.read_csv(RES_DIR / "model_benchmark.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # (a) Feature Ablation (F1..F5)
    ax = axes[0]
    order_f = [
        "F1_RawMonomer_RDKit",
        "F2_Trimer_RDKit",
        "F3_Trimer_RDKit_PolyNorm",
        "F4_Trimer_Fingerprints",
        "F5_Hybrid_Trimer_PN_FP",
    ]
    short_names = {
        "F1_RawMonomer_RDKit": "F1: Monomer\nRDKit",
        "F2_Trimer_RDKit": "F2: Trimer\nRDKit",
        "F3_Trimer_RDKit_PolyNorm": "F3: Trimer\n+PolyNorm",
        "F4_Trimer_Fingerprints": "F4: Trimer\nFP Only",
        "F5_Hybrid_Trimer_PN_FP": "F5: Hybrid\n(Full)",
    }
    sub_abl = abl[abl["FeatureSet"].isin(order_f)].copy()
    sub_abl["Label"] = sub_abl["FeatureSet"].map(short_names)
    lbl_order = [short_names[k] for k in order_f]

    sns.barplot(
        data=sub_abl, x="Label", y="Test_R2", hue="Model",
        order=lbl_order, palette=["#2e75b6", "#f79646"], ax=ax
    )
    ymin = max(0.70, sub_abl["Test_R2"].min() - 0.04)
    ax.set_ylim(ymin, min(1.0, sub_abl["Test_R2"].max() + 0.035))
    ax.set_ylabel("Independent Test $R^2$")
    ax.set_xlabel("Feature Representation")
    ax.set_title("Feature Representation Ablation Study")
    ax.grid(axis="y", ls=":", alpha=0.5)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2, rotation=90)
    ax.legend(title="Model", frameon=True)
    add_panel_label(ax, "(a)")

    # (b) 9-Model Benchmark (including Stacking-Tree screening model): Random vs Scaffold Split
    ax = axes[1]
    st3_path = RES_DIR / "stacking_tree_benchmark.json"
    if st3_path.exists():
        st3 = json.loads(st3_path.read_text(encoding="utf-8"))
        st3_row = pd.DataFrame([{
            "Model": "Stacking-Tree",
            "Random_Train_R2": st3["Random_Train_R2"],
            "Random_Test_R2": st3["Random_Test_R2"],
            "Random_Test_RMSE": st3["Random_Test_RMSE"],
            "Random_Test_MAE": st3["Random_Test_MAE"],
            "Scaffold_Test_R2": st3["Scaffold_Test_R2"],
            "Scaffold_Test_RMSE": st3["Scaffold_Test_RMSE"],
            "Scaffold_Test_MAE": st3["Scaffold_Test_MAE"],
        }])
        bench_all = pd.concat([bench, st3_row], ignore_index=True)
    else:
        bench_all = bench
    bench_sorted = bench_all.sort_values("Random_Test_R2", ascending=True)
    y_pos = np.arange(len(bench_sorted))
    h = 0.36
    b1 = ax.barh(y_pos + h / 2, bench_sorted["Random_Test_R2"], height=h, color="#1f4e79", label="Random Split")
    b2 = ax.barh(y_pos - h / 2, bench_sorted["Scaffold_Test_R2"], height=h, color="#c0504d", alpha=0.85, label="Scaffold Split (OOD)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(bench_sorted["Model"])
    ax.set_xlim(max(0.55, bench_sorted["Scaffold_Test_R2"].min() - 0.06), 0.96)
    ax.set_ylim(-1.45, len(bench_sorted) - 0.35)
    ax.set_xlabel("Test Set $R^2$")
    ax.set_title("9-Model Benchmark: Random vs. Scaffold Split")
    ax.grid(axis="x", ls=":", alpha=0.5)
    for bar in b1:
        w = bar.get_width()
        ax.text(w + 0.004, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.2)
    for bar in b2:
        w = bar.get_width()
        ax.text(w + 0.004, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.2)
    ax.legend(loc="lower center", ncol=2, framealpha=0.95, frameon=True)
    add_panel_label(ax, "(b)")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "Fig2_ablation_and_models.png")
    plt.close()


def fig3_parity_and_families():
    te_r = pd.read_csv(RES_DIR / "test_predictions_random_uq.csv")
    te_s = pd.read_csv(RES_DIR / "test_predictions_scaffold.csv")
    fam_p = pd.read_csv(RES_DIR / "family_performance.csv")
    with open(RES_DIR / "master_summary.json", encoding="utf-8") as f:
        summ = json.load(f)

    best_name = summ["best_model"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # (a) Random Split Parity
    ax = axes[0]
    ax.scatter(te_r["Tg"], te_r["Pred_Tg"], s=18, alpha=0.55, c="#2e75b6", edgecolors="none")
    lims = [120, 780]
    ax.plot(lims, lims, "k--", lw=1.3, label="y = x")
    ax.fill_between(lims, [l - 30 for l in lims], [l + 30 for l in lims], color="gray", alpha=0.14, label="±30 K")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Compiled $T_g$ (K)")
    ax.set_ylabel("Predicted $T_g$ (K)")
    ax.set_title(f"Random Split Parity ({best_name})")
    rm = summ["best_random_metrics"]
    ax.text(0.05, 0.77, f"$R^2$ = {rm['R2']:.4f}\nRMSE = {rm['RMSE']:.2f} K\nMAE = {rm['MAE']:.2f} K",
            transform=ax.transAxes, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc"), fontsize=9.2)
    ax.legend(loc="lower right", frameon=True)
    add_panel_label(ax, "(a)")

    # (b) Scaffold Split Parity
    ax = axes[1]
    ax.scatter(te_s["Tg"], te_s["Pred_Tg"], s=18, alpha=0.55, c="#c0504d", edgecolors="none")
    ax.plot(lims, lims, "k--", lw=1.3, label="y = x")
    ax.fill_between(lims, [l - 30 for l in lims], [l + 30 for l in lims], color="gray", alpha=0.14, label="±30 K")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Compiled $T_g$ (K)")
    ax.set_ylabel("Predicted $T_g$ (K)")
    ax.set_title(f"Scaffold Split Parity ({best_name})")
    sm = summ["best_scaffold_metrics"]
    ax.text(0.05, 0.77, f"$R^2$ = {sm['R2']:.4f}\nRMSE = {sm['RMSE']:.2f} K\nMAE = {sm['MAE']:.2f} K",
            transform=ax.transAxes, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc"), fontsize=9.2)
    ax.legend(loc="lower right", frameon=True)
    add_panel_label(ax, "(b)")

    # (c) Per-Family Test MAE
    ax = axes[2]
    fam_s = fam_p.sort_values("MAE", ascending=True)
    lbls = [f"{r['Family'].replace('_', ' ')}\n(n={int(r['N_Test'])})" for _, r in fam_s.iterrows()]
    colors = plt.cm.coolwarm(np.linspace(0.15, 0.85, len(fam_s)))
    bars = ax.barh(lbls, fam_s["MAE"], color=colors)
    ax.set_xlabel("Test Set MAE (K)")
    ax.set_title("Per-Family Prediction Error")
    ax.grid(axis="x", ls=":", alpha=0.5)
    for bar, (_, r) in zip(bars, fam_s.iterrows()):
        ax.text(bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2,
                f"{r['MAE']:.1f} K ($R^2$={r['R2']:.2f})", va="center", fontsize=8.0)
    ax.set_xlim(0, fam_s["MAE"].max() * 1.42)
    add_panel_label(ax, "(c)", x=-0.22)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "Fig3_parity_and_families.png")
    plt.close()


def fig4_uncertainty_and_ad():
    te_r = pd.read_csv(RES_DIR / "test_predictions_random_uq.csv")
    uq_q = pd.read_csv(RES_DIR / "uq_quartiles.csv")
    ad_b = pd.read_csv(RES_DIR / "ad_similarity_bins.csv")
    with open(RES_DIR / "master_summary.json", encoding="utf-8") as f:
        summ = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # (a) CQR 90% Prediction Intervals on evenly sampled 100 sorted test points
    ax = axes[0]
    te_sorted = te_r.sort_values("Pred_Tg").reset_index(drop=True)
    idxs = np.linspace(0, len(te_sorted) - 1, 100, dtype=int)
    sub = te_sorted.iloc[idxs].reset_index(drop=True)
    x_idx = np.arange(len(sub))
    ax.fill_between(x_idx, sub["CQR_Low"], sub["CQR_High"], color="#4bacc6", alpha=0.28, label="90% CQR Interval")
    ax.plot(x_idx, sub["Pred_Tg"], color="#1f4e79", lw=1.2, label="Predicted $T_g$")
    cov = sub["Covered_90"].values
    ax.scatter(x_idx[cov], sub["Tg"].values[cov], s=14, color="#2ca02c", zorder=3, label="Covered $T_g$")
    ax.scatter(x_idx[~cov], sub["Tg"].values[~cov], s=22, marker="x", color="#c0504d", zorder=4, label="Uncovered $T_g$")
    ax.set_xlabel("Sorted Test Polymer Index (Sampled n=100)")
    ax.set_ylabel("$T_g$ (K)")
    ax.set_title(f"CQR 90% Intervals (Cov = {summ['cqr_90']['empirical_coverage']*100:.1f}%)")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)
    add_panel_label(ax, "(a)")

    # (b) Error vs Uncertainty Quartiles
    ax = axes[1]
    x_q = np.arange(len(uq_q))
    w = 0.36
    b1 = ax.bar(x_q - w / 2, uq_q["MAE"], width=w, color="#2e75b6", label="MAE (K)")
    b2 = ax.bar(x_q + w / 2, uq_q["RMSE"], width=w, color="#f79646", label="RMSE (K)")
    ax.set_xticks(x_q)
    ax.set_xticklabels(uq_q["UQ_Quartile"], rotation=12)
    ax.set_ylabel("Prediction Error (K)")
    ax.set_title(f"Error vs. CQR Uncertainty (ρ = {summ['cqr_90']['spearman_width_error']:.3f})")
    ax.grid(axis="y", ls=":", alpha=0.5)
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{bar.get_height():.1f}", ha="center", fontsize=8.2)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{bar.get_height():.1f}", ha="center", fontsize=8.2)
    ax.legend(frameon=True)
    add_panel_label(ax, "(b)")

    # (c) Applicability Domain: Error vs Tanimoto Similarity
    ax = axes[2]
    x_a = np.arange(len(ad_b))
    bars = ax.bar(x_a, ad_b["MAE"], width=0.52, color=["#c0504d", "#f79646", "#4bacc6", "#1f4e79"])
    ax.set_xticks(x_a)
    bin_disp = {"<0.40": "≤0.40", "<=0.40": "≤0.40", "0.40-0.60": "0.40–0.60", "0.60-0.80": "0.60–0.80", "0.80-1.00": ">0.80", ">0.80": ">0.80"}
    ax.set_xticklabels([f"{bin_disp.get(str(b), str(b))}\n(n={int(n)})" for b, n in zip(ad_b["Sim_Bin"], ad_b["N"])])
    ax.set_xlabel("Nearest-Neighbor Tanimoto Similarity")
    ax.set_ylabel("Test Set MAE (K)")
    ax.set_title(f"Applicability Domain (ρ = {summ['cqr_90']['spearman_tanimoto_error']:.3f})")
    ax.grid(axis="y", ls=":", alpha=0.5)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{bar.get_height():.1f} K", ha="center", fontsize=8.5)
    add_panel_label(ax, "(c)")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "Fig4_uncertainty_and_ad.png")
    plt.close()


def fig5_shap_global_and_dependence():
    shap_vals = np.load(RES_DIR / "shap_values_test.npy")
    X_int = pd.read_csv(RES_DIR / "X_interp_test.csv")
    g_shap = pd.read_csv(RES_DIR / "shap_global_importance.csv")

    # Save standalone high-res SHAP beeswarm + top 3 dependence plots as 2x2 grid
    fig = plt.figure(figsize=(13.5, 10.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.28)

    # (a) Custom clean beeswarm for top 12 features
    ax0 = fig.add_subplot(gs[0, 0])
    top12 = g_shap.head(12)["Feature"].tolist()[::-1]
    cmap = plt.cm.coolwarm
    for yi, feat in enumerate(top12):
        f_idx = X_int.columns.get_loc(feat)
        sv = shap_vals[:, f_idx]
        fv = X_int[feat].values
        # Clip feature colors to 5-95 percentile for visual clarity
        lo, hi = np.percentile(fv, 5), np.percentile(fv, 95)
        norm_fv = np.clip((fv - lo) / (hi - lo + 1e-12), 0, 1)
        jitter = np.random.RandomState(42 + yi).normal(0, 0.14, size=len(sv))
        ax0.scatter(sv, yi + jitter, c=norm_fv, cmap=cmap, s=8, alpha=0.65, edgecolors="none")
    ax0.axvline(0, color="black", lw=0.9, ls="--")
    ax0.set_yticks(range(len(top12)))
    ax0.set_yticklabels(top12, fontsize=9.0)
    ax0.set_xlabel("SHAP Value (Impact on $T_g$ in K)")
    ax0.set_title("Global SHAP Summary (Top 12 Descriptors)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cbar = plt.colorbar(sm, ax=ax0, fraction=0.04, pad=0.02)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature Value", fontsize=8.5)
    add_panel_label(ax0, "(a)", x=-0.28)

    # (b), (c), (d): Top 3 dependence plots
    top3 = g_shap.head(3)["Feature"].tolist()
    panel_lbls = ["(b)", "(c)", "(d)"]
    positions = [gs[0, 1], gs[1, 0], gs[1, 1]]
    color_feats = [top3[1], top3[0], top3[0]]  # color by strongest companion driver

    for pos, feat, cfeat, plbl in zip(positions, top3, color_feats, panel_lbls):
        ax = fig.add_subplot(pos)
        f_idx = X_int.columns.get_loc(feat)
        x_val = X_int[feat].values
        y_sv = shap_vals[:, f_idx]
        c_val = X_int[cfeat].values
        lo, hi = np.percentile(c_val, 5), np.percentile(c_val, 95)
        sc = ax.scatter(x_val, y_sv, c=np.clip(c_val, lo, hi), cmap="viridis", s=12, alpha=0.65, edgecolors="none")
        ax.axhline(0, color="gray", ls="--", lw=0.9)
        # Binned trend line
        q_edges = np.unique(np.quantile(x_val, np.linspace(0.02, 0.98, 16)))
        if len(q_edges) >= 4:
            bx, by = [], []
            for k in range(len(q_edges) - 1):
                m = (x_val >= q_edges[k]) & (x_val <= q_edges[k + 1])
                if m.sum() >= 5:
                    bx.append(np.median(x_val[m]))
                    by.append(np.mean(y_sv[m]))
            ax.plot(bx, by, color="#c0504d", lw=2.0, label="Binned mean trend")
        ax.set_xlabel(feat)
        ax.set_ylabel(f"SHAP Value for {feat} (K)")
        ax.set_title(f"SHAP Dependence: {feat}")
        cb = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label(cfeat, fontsize=8.5)
        ax.legend(loc="best", fontsize=8.5, frameon=True)
        add_panel_label(ax, plbl)

    plt.savefig(FIG_DIR / "Fig5_shap_global_and_dependence.png")
    plt.close()


def fig6_shap_family_heatmap():
    hm = pd.read_csv(RES_DIR / "shap_family_heatmap.csv", index_col=0)
    hm.columns = [c.replace("_", "\n") for c in hm.columns]

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    sns.heatmap(
        hm, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.6, linecolor="white",
        cbar_kws={"label": "Normalized SHAP Contribution (%)"}, ax=ax
    )
    ax.set_title("Polymer-Family-Stratified SHAP Attribution Profile (Normalized %)")
    ax.set_xlabel("Polymer Family")
    ax.set_ylabel("Top 12 Interpretable Trimer + PolyNorm Descriptors")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "Fig6_shap_family_heatmap.png")
    plt.close()


def fig7_virtual_screening_pareto():
    df_v = pd.read_csv(RES_DIR / "virtual_screening_all.csv")
    pareto = pd.read_csv(RES_DIR / "virtual_pareto_candidates.csv")

    fig = plt.figure(figsize=(14.0, 6.2))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.20)

    # (a) Pareto Screening Landscape
    ax = fig.add_subplot(gs[0, 0])
    out_dom = df_v[~df_v["In_Domain"]]
    in_dom = df_v[df_v["In_Domain"]]
    ax.scatter(out_dom["SA_Score"], out_dom["Pred_Tg_K"], s=14, color="#cccccc", alpha=0.45, label=f"Out-of-Domain (n={len(out_dom)})")
    sc = ax.scatter(
        in_dom["SA_Score"], in_dom["Pred_Tg_K"], c=in_dom["CQR_HalfWidth_K"],
        cmap="viridis_r", s=24, alpha=0.80, edgecolors="none", label=f"In-Domain Filtered (n={len(in_dom)})"
    )
    # Highlight target high-Tg / easy synthesis zone
    ax.axhspan(550, df_v["Pred_Tg_K"].max() + 20, xmin=0, xmax=(3.2 - df_v["SA_Score"].min()) / (df_v["SA_Score"].max() - df_v["SA_Score"].min()),
               color="#2ca02c", alpha=0.08)
    ax.axhline(550, color="#2ca02c", ls=":", lw=1.2)
    ax.axvline(3.2, color="#2ca02c", ls=":", lw=1.2)
    ax.text(1.38, 650, "Target Zone:\n$T_g \\geq 550$ K & SA $\\leq 3.2$", fontsize=8.5, color="#1d6f1d", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#a8d5a8", alpha=0.85))

    # Pareto frontier line
    p_sorted = pareto.sort_values("SA_Score")
    ax.plot(p_sorted["SA_Score"], p_sorted["Pred_Tg_K"], color="#c0504d", lw=2.0, ls="-", zorder=4, label=f"Pareto Front (n={len(pareto)})")
    ax.scatter(p_sorted["SA_Score"], p_sorted["Pred_Tg_K"], color="#c0504d", s=55, marker="*", zorder=5, edgecolor="black", linewidth=0.5)

    cb = plt.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("CQR 90% Half-Width Uncertainty (K)", fontsize=9.0)
    ax.set_xlabel("Synthetic Accessibility Score (SA Score, lower = easier)")
    ax.set_ylabel("Predicted $T_g$ (K)")
    ax.set_title(f"UQ-Guided Virtual Screening ({len(df_v):,} Novel Polymers)")
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)
    add_panel_label(ax, "(a)")

    # (b) 2D RDKit Chemical Structures of Top 6 Diverse Pareto Candidates (SA <= 3.5, highest Tg)
    ax_mol = fig.add_subplot(gs[0, 1])
    top_show = pareto[pareto["SA_Score"] <= 3.8].head(6)
    if len(top_show) < 6:
        top_show = pareto.head(6)
    mols = [Chem.MolFromSmiles(s) for s in top_show["SMILES"]]
    legends = [
        f"#{i+1} {r['Design_Class']}\nTg={r['Pred_Tg_K']:.0f}K [{r['CQR_Low_K']:.0f}-{r['CQR_High_K']:.0f}] | SA={r['SA_Score']:.2f}"
        for i, (_, r) in enumerate(top_show.iterrows())
    ]
    img = Draw.MolsToGridImage(mols, molsPerRow=2, subImgSize=(380, 260), legends=legends)
    ax_mol.imshow(img)
    ax_mol.axis("off")
    ax_mol.set_title("Top 6 Pareto-Optimal Novel Polymer Repeat Units", pad=10)
    add_panel_label(ax_mol, "(b)", x=-0.10, y=1.05)

    plt.savefig(FIG_DIR / "Fig7_virtual_screening_pareto.png")
    plt.close()


def fig8_commercial_validation():
    comm = pd.read_csv(RES_DIR / "commercial_polymers.csv").dropna(subset=["Exp_Tg_K", "OOF_Pred_Tg_K"])
    comm = comm.sort_values("Exp_Tg_K", ascending=True).reset_index(drop=True)

    shap_vals = np.load(RES_DIR / "shap_values_test.npy")
    X_int = pd.read_csv(RES_DIR / "X_interp_test.csv")
    te_r = pd.read_csv(RES_DIR / "test_predictions_random_uq.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # (a) Commercial Polymers Benchmark
    ax = axes[0]
    y_pos = np.arange(len(comm))
    h = 0.36
    ax.barh(y_pos - h / 2, comm["Exp_Tg_K"], height=h, color="#1f4e79", label="Dataset $T_g$ (K)")
    ax.barh(y_pos + h / 2, comm["OOF_Pred_Tg_K"], height=h, color="#f79646", label="Predicted $T_g$ (Internal 5-Fold OOF)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(comm["Polymer"])
    ax.set_xlabel("Glass Transition Temperature $T_g$ (K)")
    ax.set_title(f"Internal 5-Fold OOF: Commercial Polymers (MAE = {comm['AbsError_K'].mean():.1f} K)")
    ax.grid(axis="x", ls=":", alpha=0.5)
    for i, r in comm.iterrows():
        ax.text(max(r["Exp_Tg_K"], r["OOF_Pred_Tg_K"]) + 8, i, f"Δ={r['Error_K']:+.1f} K", va="center", fontsize=8.3)
    ax.set_xlim(0, max(comm["Exp_Tg_K"].max(), comm["OOF_Pred_Tg_K"].max()) + 110)
    ax.legend(loc="lower right", frameon=True)
    add_panel_label(ax, "(a)", x=-0.22)

    # (b) Local SHAP Contrast: One Low-Tg Flexible Polymer vs One High-Tg Rigid Polyimide from Test Set
    ax = axes[1]
    low_idx = int(te_r["Tg"].idxmin())
    high_idx = int(te_r["Tg"].idxmax())
    sv_low = shap_vals[low_idx]
    sv_high = shap_vals[high_idx]
    diff = np.abs(sv_high - sv_low)
    top8_idx = np.argsort(diff)[-8:]
    feats = [X_int.columns[i] for i in top8_idx]
    y_p = np.arange(len(feats))
    ax.barh(y_p - 0.18, sv_low[top8_idx], height=0.34, color="#4bacc6",
            label=f"Low-$T_g$ ({te_r.loc[low_idx, 'family'].replace('_', ' ')}, $T_g$={te_r.loc[low_idx, 'Tg']:.0f} K)")
    ax.barh(y_p + 0.18, sv_high[top8_idx], height=0.34, color="#c0504d",
            label=f"High-$T_g$ ({te_r.loc[high_idx, 'family'].replace('_', ' ')}, $T_g$={te_r.loc[high_idx, 'Tg']:.0f} K)")
    ax.axvline(0, color="black", lw=0.9)
    ax.set_yticks(y_p)
    ax.set_yticklabels(feats)
    ax.set_xlabel("Local SHAP Contribution to $T_g$ (K)")
    ax.set_title("Local SHAP Attribution Contrast: Low-$T_g$ vs. High-$T_g$")
    ax.grid(axis="x", ls=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)
    add_panel_label(ax, "(b)", x=-0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "Fig8_commercial_validation.png")
    plt.close()


def main():
    print("Generating all 8 publication-quality 300-DPI figures...")
    fig1_dataset_and_families()
    print("  [1/8] Fig1_dataset_and_families.png")
    fig2_ablation_and_models()
    print("  [2/8] Fig2_ablation_and_models.png")
    fig3_parity_and_families()
    print("  [3/8] Fig3_parity_and_families.png")
    fig4_uncertainty_and_ad()
    print("  [4/8] Fig4_uncertainty_and_ad.png")
    fig5_shap_global_and_dependence()
    print("  [5/8] Fig5_shap_global_and_dependence.png")
    fig6_shap_family_heatmap()
    print("  [6/8] Fig6_shap_family_heatmap.png")
    fig7_virtual_screening_pareto()
    print("  [7/8] Fig7_virtual_screening_pareto.png")
    fig8_commercial_validation()
    print("  [8/8] Fig8_commercial_validation.png")
    print("All 8 figures generated successfully!")


if __name__ == "__main__":
    main()
