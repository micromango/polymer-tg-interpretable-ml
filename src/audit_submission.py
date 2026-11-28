import json
import re
import zipfile
from pathlib import Path

import docx
import pandas as pd

base = Path(__file__).resolve().parent.parent
res = base / "results_sci"
pkg = base / "submission_package"
tex = (pkg / "latex" / "manuscript.tex").read_text(encoding="utf-8")
bib = (pkg / "latex" / "references.bib").read_text(encoding="utf-8")
bld = (base / "src" / "build_submission_docs.py").read_text(encoding="utf-8")
cl = (pkg / "Cover_Letter.md").read_text(encoding="utf-8")

errors = []

print("=== 1. LaTeX Citation Key Integrity ===")
bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
cited_keys = set()
for grp in re.findall(r"\\cite\{([^}]+)\}", tex):
    for k in grp.split(","):
        cited_keys.add(k.strip())
print("BibTeX entries:", len(bib_keys), "| Cited in tex:", len(cited_keys))
if cited_keys - bib_keys:
    errors.append(f"Missing from bib: {cited_keys - bib_keys}")
if bib_keys - cited_keys:
    errors.append(f"Uncited in bib: {bib_keys - cited_keys}")

print("\n=== 2. LaTeX Figure Citation Order ===")
fig_refs = re.findall(r"Fig\.~\\ref\{([^}]+)\}", tex)
seen = []
for r in fig_refs:
    if r not in seen:
        seen.append(r)
expected_order = ["fig:dataset", "fig:ablation", "fig:parity", "fig:uq", "fig:shap_global", "fig:shap_fam", "fig:pareto", "fig:commercial"]
print("Order of first figure citation in tex:", seen)
if seen != expected_order:
    errors.append(f"Figure citation order mismatch: {seen} != {expected_order}")

print("\n=== 3. Word/PDF [n] Citation Check ===")
ref_lines = re.findall(r'"\[(\d+)\]\s+([^"]+)"', bld)
ref_map = {int(k): v[:55] for k, v in ref_lines}
print("Word/PDF REFERENCES count:", len(ref_map))
sec_part = bld.split("SECTIONS = [")[1].split("FIGURES = [")[0]
decl_part = bld.split('("Data and Code Availability", "')[1].split('")')[0]
nums = set()
for grp in re.findall(r"\[([0-9,]+)\]", sec_part + decl_part):
    for x in grp.split(","):
        nums.add(int(x))
print("Cited [n] count:", len(nums))
if set(ref_map.keys()) - nums:
    errors.append(f"Uncited in Word/PDF: {sorted(set(ref_map.keys()) - nums)}")
if nums - set(ref_map.keys()):
    errors.append(f"Out-of-range in Word/PDF: {sorted(nums - set(ref_map.keys()))}")

print("\n=== 4. Exact Numeric Verification against results_sci/ (Tables 1-4 & Summary) ===")
df = pd.read_csv(res / "curated_dataset.csv")
fs = pd.read_csv(res / "family_stats.csv")
for _, r in fs.iterrows():
    for col, fmt in [("mean", ".1f"), ("std", ".1f"), ("median", ".1f"), ("min", ".1f"), ("max", ".1f")]:
        s = format(r[col], fmt)
        if s not in tex or s not in bld:
            errors.append(f"Table 1 mismatch for {r['family']} {col}={s}")
print("Table 1 verified against family_stats.csv.")

abl = pd.read_csv(res / "ablation_results.csv")
for _, r in abl.iterrows():
    for col, fmt in [("CV_R2_Mean", ".4f"), ("Test_R2", ".4f"), ("Test_RMSE", ".2f"), ("Test_MAE", ".2f")]:
        s = format(r[col], fmt)
        if s not in tex or s not in bld:
            errors.append(f"Table 2 mismatch for {r['FeatureSet']} {r['Model']} {col}={s}")
print("Table 2 verified against ablation_results.csv.")

bench = pd.read_csv(res / "model_benchmark.csv")
st3 = json.loads((res / "stacking_tree_benchmark.json").read_text(encoding="utf-8"))
bench_all = pd.concat([bench, pd.DataFrame([st3])], ignore_index=True)
for _, r in bench_all.iterrows():
    for col, fmt in [
        ("Random_Train_R2", ".4f"),
        ("Random_Test_R2", ".4f"),
        ("Random_Test_RMSE", ".2f"),
        ("Random_Test_MAE", ".2f"),
        ("Scaffold_Test_R2", ".4f"),
        ("Scaffold_Test_RMSE", ".2f"),
        ("Scaffold_Test_MAE", ".2f"),
    ]:
        s = format(r[col], fmt)
        if s not in tex or s not in bld:
            errors.append(f"Table 3 mismatch for {r['Model']} {col}={s}")
print("Table 3 verified against model_benchmark.csv + stacking_tree_benchmark.json.")

par = pd.read_csv(res / "virtual_pareto_candidates.csv").head(10)
for idx, r in par.iterrows():
    for col, fmt in [("Pred_Tg_K", ".1f"), ("CQR_Low_K", ".1f"), ("CQR_High_K", ".1f"), ("SA_Score", ".2f"), ("Max_Tanimoto", ".2f")]:
        s = format(r[col], fmt)
        if s not in tex or s not in bld:
            errors.append(f"Table 4 mismatch for Rank {idx+1} {col}={s}")
print("Table 4 verified against virtual_pareto_candidates.csv.")

summ = json.loads((res / "master_summary.json").read_text(encoding="utf-8"))
cov_s = f"{summ['cqr_90']['empirical_coverage'] * 100:.2f}"
if cov_s not in tex or cov_s not in bld or cov_s not in cl:
    errors.append(f"CQR coverage {cov_s}% missing in tex/bld/cl")
print(f"CQR empirical coverage verified: {cov_s}%")

print("\n=== 5. Highlights.txt & Word Table Headers ===")
hl_lines = (pkg / "Highlights.txt").read_text(encoding="utf-8").splitlines()
print(f"Highlights.txt lines: {len(hl_lines)}, max line len: {max(len(x) for x in hl_lines)}")
if len(hl_lines) != 5:
    errors.append(f"Highlights.txt must have exactly 5 lines, got {len(hl_lines)}")
for i, line in enumerate(hl_lines, 1):
    bullet_body = line[2:] if line.startswith("- ") else line
    if len(bullet_body) > 85:
        errors.append(f"Highlight {i} exceeds 85 chars: {len(bullet_body)}")

d = docx.Document(str(pkg / "Manuscript_Submission.docx"))
print(f"Word tables: {len(d.tables)} | all have w:tblHeader: {all('w:tblHeader' in t.rows[0]._tr.xml for t in d.tables)}")
if not all("w:tblHeader" in t.rows[0]._tr.xml for t in d.tables):
    errors.append("Some Word tables are missing w:tblHeader for repeating header rows.")

print("\n=== 6. Check Forbidden Overclaims & Stale Numbers ===")
for kw in [
    "state-of-the-art",
    "high-confidence",
    "414.95",
    "111.7",
    "626.8",
    "DSDA",
    "90.93",
    "135.48",
    "12.96",
    "11.74",
    "32.03",
    "510 in-domain",
    "15 Pareto",
    "Target Journal",
    "Mechanistic",
    "mechanistic",
    "universal primary",
    "progressive gains",
]:
    if kw in tex or kw in bld or kw in cl:
        errors.append(f"FOUND stale/forbidden phrase '{kw}': tex={kw in tex}, bld={kw in bld}, cl={kw in cl}")

print("\n=== 7. LaTeX ZIP Contents & Freshness ===")
with zipfile.ZipFile(pkg / "Elsevier_LaTeX_Bundle.zip") as zf:
    for info in zf.infolist():
        print(f"  {info.filename:45s} {info.file_size:8d} bytes  {info.date_time}")

if errors:
    print("\n!!! AUDIT FAILED WITH ERRORS !!!")
    for e in errors:
        print("  -", e)
    raise SystemExit(1)
else:
    print("\n=== ALL AUDIT CHECKS PASSED (0 ERRORS) ===")
