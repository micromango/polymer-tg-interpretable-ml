import json
import warnings
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
RES_DIR = BASE_DIR / "results_sci"
OUT_DIR = BASE_DIR / "submission_package"
OUT_DIR.mkdir(exist_ok=True)


def make_graphical_abstract():
    """Create Elsevier-compliant 300-DPI Graphical Abstract (15 x 6 inches -> 4500 x 1800 px)."""
    pareto = pd.read_csv(RES_DIR / "virtual_pareto_candidates.csv")
    te_r = pd.read_csv(RES_DIR / "test_predictions_random_uq.csv")
    uq_q = pd.read_csv(RES_DIR / "uq_quartiles.csv")
    g_shap = pd.read_csv(RES_DIR / "shap_global_importance.csv")
    summ = json.loads((RES_DIR / "master_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(15.0, 6.0), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # Top Title Banner
    banner = patches.FancyBboxPatch(
        (0.25, 5.15), 14.5, 0.68,
        boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor="#1b365d", edgecolor="none"
    )
    ax.add_patch(banner)
    ax.text(
        7.5, 5.49,
        "Chain-Topology-Aware Interpretable ML & UQ-Guided Screening for Polymer Tg",
        color="white", fontsize=15.5, fontweight="bold", ha="center", va="center",
        fontfamily="DejaVu Sans"
    )

    # Four stage cards
    card_specs = [
        (0.25, 0.30, 3.20, 4.60, "#eef4fa", "#2e75b6", "1. Chain-Topology Featurization"),
        (3.85, 0.30, 3.30, 4.60, "#f4f8f1", "#38761d", "2. Dual-Split Stacking & CQR UQ"),
        (7.55, 0.30, 3.25, 4.60, "#fdf4ec", "#d97706", "3. Family-Stratified SHAP"),
        (11.20, 0.30, 3.55, 4.60, "#f9eff2", "#b91c1c", "4. Pareto Virtual Discovery"),
    ]
    for x, y, w, h, fc, ec, title in card_specs:
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=2.0
        )
        ax.add_patch(box)
        hdr = patches.FancyBboxPatch(
            (x, y + h - 0.55), w, 0.55,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=ec, edgecolor="none"
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.275, title, color="white", fontsize=11.0, fontweight="bold", ha="center", va="center")

    # Arrows between cards
    for ax_x in [3.50, 7.20, 10.85]:
        ax.annotate(
            "", xy=(ax_x + 0.33, 2.60), xytext=(ax_x - 0.02, 2.60),
            arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=2.5, color="#444444")
        )

    # --- Card 1 Content ---
    c1_lines = [
        ("7,170 Linear Homopolymers", 11.2, "bold", "#1b365d"),
        ("Tg: 134–768 K | 2,963 Scaffolds", 9.6, "normal", "#333333"),
        ("10 Chemical Families (SMARTS)", 9.6, "normal", "#333333"),
        ("", 6, "normal", "#333333"),
        ("Head-to-Tail Trimerization (n=3)", 10.5, "bold", "#2e75b6"),
        ("Restores inter-unit ester, amide,\nimide & ether junctions (* -> C)", 9.2, "normal", "#333333"),
        ("", 6, "normal", "#333333"),
        ("Hybrid 1,403-dim Representation", 10.5, "bold", "#2e75b6"),
        ("• Trimer RDKit 2D (195 dims)\n• 17 PolyNorm Rigidity Ratios\n• ECFP4 (1024) + MACCS (167)", 9.3, "normal", "#222222"),
    ]
    yc = 4.05
    for txt, fs, fw, col in c1_lines:
        if not txt:
            yc -= 0.18
            continue
        ax.text(1.85, yc, txt, fontsize=fs, fontweight=fw, color=col, ha="center", va="top")
        yc -= 0.36 if "\n" not in txt else 0.28 * (txt.count("\n") + 1.55)

    # --- Card 2 Content: Mini Parity Plot + Key Metrics ---
    ax_p = fig.add_axes([0.285, 0.345, 0.185, 0.305])
    ax_p.scatter(te_r["Tg"], te_r["Pred_Tg"], s=4, alpha=0.45, color="#2e75b6", edgecolors="none")
    ax_p.plot([130, 760], [130, 760], "k--", lw=1.0)
    ax_p.set_xlim(130, 760)
    ax_p.set_ylim(130, 760)
    ax_p.set_xlabel("Compiled Tg (K)", fontsize=8.0)
    ax_p.set_ylabel("Pred. Tg (K)", fontsize=8.0)
    ax_p.tick_params(labelsize=7.5)
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(False)
    ax_p.set_title("Stacking Ensemble", fontsize=9.0, fontweight="bold", pad=4)

    rm = summ["best_random_metrics"]
    sm = summ["best_scaffold_metrics"]
    cov_pct = summ["cqr_90"]["empirical_coverage"] * 100.0
    q1_mae = float(uq_q.iloc[0]["MAE"])
    q4_mae = float(uq_q.iloc[-1]["MAE"])
    ax.text(
        5.50, 1.56,
        f"Random Split:  R² = {rm['R2']:.4f} | MAE = {rm['MAE']:.1f} K\n"
        f"Scaffold OOD:  R² = {sm['R2']:.4f} | MAE = {sm['MAE']:.1f} K\n\n"
        f"CQR 90% UQ:  {cov_pct:.2f}% Coverage\n"
        f"Q1 Low-UQ MAE = {q1_mae:.1f} K (Q4 = {q4_mae:.1f} K)",
        fontsize=9.1, fontweight="bold", color="#1f4e22", ha="center", va="top",
        linespacing=1.38
    )

    # --- Card 3 Content: Key Physical Drivers Bar + Family Insights ---
    ax_s = fig.add_axes([0.560, 0.365, 0.140, 0.285])
    top4 = g_shap.head(4).iloc[::-1]
    short_map = {"RotatableBondRatio": "RotBond", "RigidityIndex": "Rigidity", "MaxPartialCharge": "MaxChg", "Kappa3": "Kappa3"}
    feats = [short_map.get(f, f) for f in top4["Feature"]]
    vals = [float(v) for v in top4["MeanAbsSHAP"]]
    cols = ["#4bacc6", "#8064a2", "#d97706", "#b91c1c"]
    ax_s.barh(feats, vals, color=cols, height=0.62)
    ax_s.set_xlabel("Mean |SHAP| (K)", fontsize=8.0)
    ax_s.tick_params(labelsize=8.0)
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)
    ax_s.set_xlim(0, 56)
    for i, v in enumerate(vals):
        ax_s.text(v + 1.2, i, f"{v:.1f}", va="center", fontsize=7.5, fontweight="bold")
    ax_s.set_title("Top TreeSHAP Features", fontsize=9.0, fontweight="bold", pad=4)

    hm = pd.read_csv(RES_DIR / "shap_family_heatmap.csv", index_col=0)
    pa_hb = float(hm.loc["NumHDonors", "Polyamide"] + hm.loc["HBondDonorDensity", "Polyamide"])
    fl_pol = float(hm.loc["MaxPartialCharge", "Fluoropolymer"] + hm.loc["TPSA", "Fluoropolymer"])
    ax.text(
        9.17, 1.66,
        "Top Model Attributions:\n"
        "• RotatableBondRatio (ρ = −0.988)\n"
        "• RigidityIndex (ρ = +0.965)\n\n"
        "Class-Specific (of 46 Feats):\n"
        f"• Polyamides: {pa_hb:.1f}% H-Bonding\n"
        f"• Fluoropolymers: {fl_pol:.1f}% Polarity",
        fontsize=8.8, color="#78350f", ha="center", va="top", linespacing=1.32
    )

    # --- Card 4 Content: Top 2 Diverse Pareto Polymer Structures + Summary ---
    vs = summ["virtual_screening"]
    ax.text(
        12.97, 4.18,
        f"{vs['total_novel_generated']:,} Novel Polymers Screened\n{vs['in_domain_count']} In-Domain  →  {vs['pareto_count']} Pareto Candidates",
        fontsize=9.6, fontweight="bold", color="#7f1d1d", ha="center", va="top", linespacing=1.35
    )

    r1 = pareto.iloc[0]
    r2 = pareto.iloc[2]  # Rank #3 Benzimidazole Polyether (diverse class!)
    m1 = Chem.MolFromSmiles(r1["SMILES"])
    m2 = Chem.MolFromSmiles(r2["SMILES"])
    img = Draw.MolsToGridImage(
        [m1, m2], molsPerRow=1, subImgSize=(460, 175),
        legends=[
            f"#1 BTDA-2-Me-p-Ph PI | Tg={r1['Pred_Tg_K']:.0f} K [{r1['CQR_Low_K']:.0f}-{r1['CQR_High_K']:.0f}] | SA={r1['SA_Score']:.2f}",
            f"#3 DPS-Benzimidazole PE | Tg={r2['Pred_Tg_K']:.0f} K [{r2['CQR_Low_K']:.0f}-{r2['CQR_High_K']:.0f}] | SA={r2['SA_Score']:.2f}",
        ]
    )
    ax_m = fig.add_axes([0.753, 0.08, 0.228, 0.50])
    ax_m.imshow(img)
    ax_m.axis("off")

    plt.savefig(OUT_DIR / "Graphical_Abstract.png", dpi=300)
    plt.close()
    print("Graphical Abstract saved to submission_package/Graphical_Abstract.png")


if __name__ == "__main__":
    make_graphical_abstract()
