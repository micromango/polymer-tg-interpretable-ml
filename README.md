# Chain-Topology-Aware Interpretable Machine Learning and Uncertainty-Guided Virtual Screening for Polymer Glass Transition Temperature

Official code, evaluation tables, and figure-generation scripts for the manuscript:

> **Chain-Topology-Aware Interpretable Machine Learning and Uncertainty-Guided Virtual Screening for Polymer Glass Transition Temperature**  
> Ruixuan Zhang  
> School of Materials Science and Engineering, Jiangsu University of Science and Technology, Zhenjiang, China  
> Contact: `252210603338@stu.just.edu.cn`

## Overview

This repository provides a reproducible computational pipeline for polymer glass transition temperature ($T_g$) prediction, calibrated uncertainty quantification, family-stratified interpretability, and Pareto virtual screening across **7,170 curated linear homopolymers** (2,963 unique Bemis–Murcko scaffolds, stratified into **10 operational rule-based structural families**):

1. **Boundary-Aware Oligomerization & `PolyNorm` Descriptors** (`src/featurizer.py`): Head-to-tail methyl-capped trimerization ($n=3$) restores inter-monomer linkages, paired with 17 heavy-atom-normalized structural rigidity/polarity ratios (`PolyNorm`) and ECFP4/MACCS fingerprints (`F5_Hybrid`, 1,403 dims), plus priority-ordered backbone-path and trimer SMARTS 10-family stratification (requiring main-chain linkage membership for Polyimide, Polyamide, Polyester, and Polyether; separating pendant-ester polyacrylates; and enforcing zero heteroatoms in aromatic hydrocarbons).
2. **Dual-Split 9-Model Benchmark & Group-Disjoint 5-Fold `GroupKFold`** (`src/run_experiments.py`, `src/benchmark_stack3.py`, `src/benchmark_group_cv.py`): Evaluates Ridge, SVR, MLP, Random Forest, Extra Trees, LightGBM, XGBoost, 4-learner `Stacking` ($R^2 = 0.9107$ random / $0.8078$ unseen singleton Murcko scaffolds), and 3-tree `Stacking-Tree` ($R^2 = 0.9089$ random / $0.8067$ singleton-focused scaffold / $0.8499 \pm 0.0137$ group-disjoint 5-fold `GroupKFold` scaffold CV) with leak-free per-fold CV preprocessing.
3. **Leak-Free Conformalized Quantile Regression (CQR) & Applicability Domain**: Preprocessing fitted strictly on proper-training subsets before calibration; exact $\lceil (1-\alpha)(n_{\mathrm{cal}}+1) \rceil$-th order statistic ($\hat{Q} = 13.75~\mathrm{K}$) achieves **91.07%** marginal test coverage (mean width $137.70~\mathrm{K}$, uncertainty–error Spearman $\rho = 0.2880, p = 8.68 \times 10^{-29}$).
4. **Family-Stratified TreeSHAP Attribution (Normalized over All 46 Features)**: Compact 46-descriptor physics-informed XGBoost ($R^2 = 0.8786$) reveals global dominance of `RotatableBondRatio` and `RigidityIndex` alongside class-dependent shifts across the six largest named structural families (polyimide rigidity: 47.7%; polyamide H-bonding: 11.4%; fluoropolymer polarity: 11.2%; polyacrylate/vinyl branching: `Kappa3` 4.7%, `BalabanJ` 4.5%).
5. **Cut-Point- and Repeat-Multiple-Invariant Virtual Screening** (`src/virtual_screening.py`, `src/finish_part6_and_figures.py`): Deduplicates candidates against all 7,170 dataset polymers and internally using empirical-formula LCM ring-closed $k$-mer SMILES (`are_periodic_equivalent`, bounded to $k_a, k_b \le 4, L \le 120$ heavy atoms), screening **1,139 dataset-novel linear homopolymers** to identify **418 in-domain candidates**, **32 high-$T_g$/low-SA targets** ($T_g \ge 550~\mathrm{K}, \mathrm{SA} \le 3.2$), and **13 Pareto-optimal $T_g$–SA candidates** ($440.3\text{--}606.8~\mathrm{K}$, $\mathrm{SA} = 1.41\text{--}2.35$).

## Repository Structure

```text
.
├── src/
│   ├── featurizer.py               # Trimerization, PolyNorm ratios, 10-family SMARTS, LCM periodic deduplication
│   ├── run_experiments.py          # Full benchmark, leak-free 5-fold CV/OOF, CQR, 46-feat SHAP, virtual screening
│   ├── benchmark_stack3.py         # Direct dual-split benchmark of Stacking-Tree screening ensemble
│   ├── benchmark_group_cv.py       # Group-disjoint 5-fold GroupKFold scaffold CV (reproduces scaffold_group_cv.json)
│   ├── virtual_screening.py        # Combinatorial novel polymer generator (LCM periodic dedup) & Pareto front
│   ├── finish_part6_and_figures.py # Full-dataset Stacking-Tree + leak-free CQR virtual screening & summary
│   ├── make_figures.py             # Generates all 8 publication figures (300 DPI)
│   ├── make_graphical_abstract.py  # Generates Graphical Abstract (300 DPI)
│   └── audit_submission.py         # Automated integrity check across results and manuscript tables
├── results_sci/                    # Evaluation metrics, GroupKFold CV, SHAP tables, CQR outputs, Pareto candidates
├── figures_sci/                    # Publication-ready Figures 1–8 (300 DPI PNG)
├── requirements.txt                # Exact Python package versions
└── LICENSE                         # MIT License (code and derived evaluation tables)
```

## Data Provenance & Acquisition

The raw compilation `tg_raw.csv` ($N_{\mathrm{raw}} = 7,174$) is sourced from the public repository [`NgoQue/GPR_Model`](https://github.com/NgoQue/GPR_Model) (retrieved November 27, 2026), which traces the compilation to:

- M. J. Uddin, J. Fan, *Interpretable Machine Learning Framework to Predict the Glass Transition Temperature of Polymers*, **Polymers** 16(8) (2024) 1049. https://doi.org/10.3390/polym16081049

As documented by Uddin and Fan (2024), this compilation combines both experimental measurements and computed/literature-derived $T_g$ records (including PoLyInfo), and `tg_raw.csv` carries no per-sample source flag or explicit redistribution license. Accordingly, `tg_raw.csv` is not redistributed here; download it directly from `NgoQue/GPR_Model` and place it at `data/tg_raw.csv` before running `src/run_experiments.py`.

## Reproduction Instructions

```bash
# 1. Create environment and install dependencies
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Place tg_raw.csv at data/tg_raw.csv, then run full pipeline
python -u src/run_experiments.py
python -u src/benchmark_stack3.py
python -u src/benchmark_group_cv.py
python -u src/finish_part6_and_figures.py

# 3. Regenerate all figures and Graphical Abstract
python -u src/make_figures.py
python -u src/make_graphical_abstract.py
```

## License

All original source code and derived evaluation tables in this repository are released under the [MIT License](LICENSE). Third-party upstream data remain subject to their original terms.
