from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from src.featurizer import build_oligomer, canonicalize_psmiles, cap_psmiles, compute_sa_score


# Chemically authentic polymer building blocks (all verified linear 2-attachment templates)
# Category 1: Dianhydride-derived Imide Cores (* attached to the two imide N atoms)
IMIDE_CORES = {
    "PMDA": "*N1C(=O)c2cc3C(=O)N(*)C(=O)c3cc2C1=O",
    "BPDA": "*N1C(=O)c2ccc(-c3ccc4C(=O)N(*)C(=O)c4c3)cc2C1=O",
    "ODPA": "*N1C(=O)c2ccc(Oc3ccc4C(=O)N(*)C(=O)c4c3)cc2C1=O",
    "BTDA": "*N1C(=O)c2ccc(C(=O)c3ccc4C(=O)N(*)C(=O)c4c3)cc2C1=O",
    "6FDA": "*N1C(=O)c2ccc(C(C(F)(F)F)(C(F)(F)F)c3ccc4C(=O)N(*)C(=O)c4c3)cc2C1=O",
    "DSDA": "*N1C(=O)c2ccc(S(=O)(=O)c3ccc4C(=O)N(*)C(=O)c4c3)cc2C1=O",
    "NTDA": "*N1C(=O)c2ccc3C(=O)N(*)C(=O)c4ccc(C1=O)c2c34",
    "CBDA": "*N1C(=O)C2C3C(=O)N(*)C(=O)C3C2C1=O",
    "CHDA": "*N1C(=O)C2CCC3C(=O)N(*)C(=O)C3C2C1=O",
    "HQDPA": "*N1C(=O)c2ccc(Oc3ccc(Oc4ccc5C(=O)N(*)C(=O)c5c4)cc3)cc2C1=O",
}

# Category 2: Diacid-derived Dicarbonyl Cores (* attached to carbonyl carbons for PA / PEs)
DIACID_CORES = {
    "Terephthaloyl": "*C(=O)c1ccc(C(=O)*)cc1",
    "Isophthaloyl": "*C(=O)c1cccc(C(=O)*)c1",
    "2,6-Naphthaloyl": "*C(=O)c1ccc2cc(C(=O)*)ccc2c1",
    "4,4-Biphenyldicarbonyl": "*C(=O)c1ccc(-c2ccc(C(=O)*)cc2)cc1",
    "FDCA_Biobased": "*C(=O)c1ccc(C(=O)*)o1",
    "Pyridine_2,6": "*C(=O)c1cccc(C(=O)*)n1",
    "DiphenylEther_DC": "*C(=O)c1ccc(Oc2ccc(C(=O)*)cc2)cc1",
    "Sulfonyl_DC": "*C(=O)c1ccc(S(=O)(=O)c2ccc(C(=O)*)cc2)cc1",
    "Cyclohexane_1,4_DC": "*C(=O)C1CCC(C(=O)*)CC1",
    "Adipoyl": "*C(=O)CCCCC(=O)*",
    "Benzophenone_DC": "*C(=O)c1ccc(C(=O)c2ccc(C(=O)*)cc2)cc1",
    "Thiophene_2,5_DC": "*C(=O)c1ccc(C(=O)*)s1",
}

# Category 3: Poly(arylene ether) / Sulfone / Ketone Electrophylic Cores
ARYL_CORES = {
    "DPS_Sulfone": "*c1ccc(S(=O)(=O)c2ccc(*)cc2)cc1",
    "DFBP_Ketone": "*c1ccc(C(=O)c2ccc(*)cc2)cc1",
    "Biphenyl_Core": "*c1ccc(-c2ccc(*)cc2)cc1",
    "Benzonitrile_Core": "*c1ccc(C#N)c(*)c1",
    "Pyridine_Core": "*c1ccc(*)nc1",
    "Fluorene_Core": "*c1ccc(C2(c3ccc(*)cc3)c3ccccc3-c3ccccc32)cc1",
    "Hexafluoro_Core": "*c1ccc(C(C(F)(F)F)(C(F)(F)F)c2ccc(*)cc2)cc1",
    "BisphenolA_Core": "*c1ccc(C(C)(C)c2ccc(*)cc2)cc1",
}

# Co-monomer spacers (used as diamines for PI/PA or diols for PEs/Polyethers)
SPACERS = {
    "p-Phenylene": "*c1ccc(*)cc1",
    "m-Phenylene": "*c1cccc(*)c1",
    "2-Me-p-Phenylene": "*c1ccc(*)c(C)c1",
    "2,5-DiMe-Phenylene": "*c1cc(C)c(*)cc1C",
    "2-CF3-p-Phenylene": "*c1ccc(*)c(C(F)(F)F)c1",
    "4,4-ODA": "*c1ccc(Oc2ccc(*)cc2)cc1",
    "3,4-ODA": "*c1ccc(Oc2cccc(*)c2)cc1",
    "4,4-MDA": "*c1ccc(Cc2ccc(*)cc2)cc1",
    "4,4-DDS": "*c1ccc(S(=O)(=O)c2ccc(*)cc2)cc1",
    "4,4-Biphenyl": "*c1ccc(-c2ccc(*)cc2)cc1",
    "TFMB": "*c1ccc(-c2ccc(*)cc2C(F)(F)F)c(C(F)(F)F)c1",
    "BAPP_Isopropylidene": "*c1ccc(C(C)(C)c2ccc(*)cc2)cc1",
    "6F_Diamine": "*c1ccc(C(C(F)(F)F)(C(F)(F)F)c2ccc(*)cc2)cc1",
    "1,5-Naphthylene": "*c1cccc2c(*)cccc12",
    "2,6-Naphthylene": "*c1ccc2cc(*)ccc2c1",
    "Fluorene_BisPh": "*c1ccc(C2(c3ccc(*)cc3)c3ccccc3-c3ccccc32)cc1",
    "Benzoxazole": "*c1ccc(-c2nc3ccc(*)cc3o2)cc1",
    "Benzimidazole": "*c1ccc(-c2nc3ccc(*)cc3[nH]2)cc1",
    "Benzothiazole": "*c1ccc(-c2nc3ccc(*)cc3s2)cc1",
    "Carbazole_3,6": "*c1ccc2c(c1)[nH]c1cc(*)ccc12",
    "Cyclohexylene_1,4": "*C1CCC(*)CC1",
    "Bicyclo_222_Octane": "*C12CCC(*)(CC1)CC2",
    "Adamantylene": "*C12CC3CC(C1)CC(*)(C3)C2",
    "Hexamethylene": "*CCCCCC*",
    "Ethylene": "*CC*",
    "2,2-DiMe-Propylene": "*CC(C)(C)C*",
    "Biphenyl_Ether_3": "*c1ccc(Oc2ccc(Oc3ccc(*)cc3)cc2)cc1",
    "Pyridine_2,5": "*c1ccc(*)nc1",
    "Pyrimidine_2,5": "*c1cnc(*)nc1",
    "Diphenyl_Thioether": "*c1ccc(Sc2ccc(*)cc2)cc1",
    "Diphenyl_Ketone": "*c1ccc(C(=O)c2ccc(*)cc2)cc1",
    "Tetrachloro_Ph": "*c1c(Cl)c(Cl)c(*)c(Cl)c1Cl",
}


def _couple_blocks(smi_a: str, smi_b: str, linker: str = "") -> str:
    """Couple two 2-star blocks A and B via optional linker (e.g., '', 'N', 'O') into a single linear PSMILES."""
    mol_a = Chem.MolFromSmiles(smi_a)
    mol_b = Chem.MolFromSmiles(smi_b)
    if mol_a is None or mol_b is None:
        return ""

    # Insert linker at both attachment ends of B if specified (e.g. 'N' -> diamine, 'O' -> diol)
    if linker:
        smi_b_linked = smi_b.replace("*", f"*{linker}") if smi_b.count("*") == 2 else ""
        # Handle ring-attachment or trailing * properly using RDKit RWMol instead of string replace
        rw_b = Chem.RWMol(mol_b)
        dummy_idxs = [a.GetIdx() for a in rw_b.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummy_idxs) != 2:
            return ""
        atomic_num = {"N": 7, "O": 8, "S": 16}[linker]
        for d_idx in dummy_idxs:
            nbrs = rw_b.GetAtomWithIdx(d_idx).GetNeighbors()
            if len(nbrs) != 1:
                return ""
            nbr_idx = nbrs[0].GetIdx()
            rw_b.RemoveBond(d_idx, nbr_idx)
            new_idx = rw_b.AddAtom(Chem.Atom(atomic_num))
            rw_b.AddBond(nbr_idx, new_idx, Chem.BondType.SINGLE)
            rw_b.AddBond(new_idx, d_idx, Chem.BondType.SINGLE)
        try:
            mol_b = rw_b.GetMol()
            Chem.SanitizeMol(mol_b)
        except Exception:
            return ""

    # Connect tail dummy of A to head dummy of B
    d_a_list = [a.GetIdx() for a in mol_a.GetAtoms() if a.GetAtomicNum() == 0]
    d_b_list = [a.GetIdx() for a in mol_b.GetAtoms() if a.GetAtomicNum() == 0]
    if len(d_a_list) != 2 or len(d_b_list) != 2:
        return ""

    d_a = d_a_list[1]
    d_b = d_b_list[0]
    nbr_a = mol_a.GetAtomWithIdx(d_a).GetNeighbors()[0].GetIdx()
    nbr_b = mol_b.GetAtomWithIdx(d_b).GetNeighbors()[0].GetIdx()

    n_a = mol_a.GetNumAtoms()
    combo = Chem.CombineMols(mol_a, mol_b)
    rw = Chem.RWMol(combo)
    rw.AddBond(nbr_a, n_a + nbr_b, Chem.BondType.SINGLE)
    for idx in sorted([d_a, n_a + d_b], reverse=True):
        rw.RemoveAtom(idx)

    try:
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out, canonical=True)
    except Exception:
        return ""


def generate_novel_library(existing_canon_smiles: Set[str]) -> pd.DataFrame:
    """Generate a diverse, chemically valid virtual screening library absent from training data."""
    records = []
    seen = set(existing_canon_smiles)

    # 1. Polyimides: Imide core + Spacer (direct N-spacer bond)
    for cname, csmi in IMIDE_CORES.items():
        for sname, ssmi in SPACERS.items():
            psmi = _couple_blocks(csmi, ssmi, linker="")
            if psmi and psmi not in seen and psmi.count("*") == 2:
                seen.add(psmi)
                records.append({
                    "SMILES": psmi,
                    "Design_Class": "Polyimide",
                    "Block_A": cname,
                    "Block_B": sname,
                })

    # 2. Polyamides: Diacid core + Diamine spacer (linker = N)
    for cname, csmi in DIACID_CORES.items():
        for sname, ssmi in SPACERS.items():
            psmi = _couple_blocks(csmi, ssmi, linker="N")
            if psmi and psmi not in seen and psmi.count("*") == 2:
                seen.add(psmi)
                records.append({
                    "SMILES": psmi,
                    "Design_Class": "Polyamide",
                    "Block_A": cname,
                    "Block_B": sname,
                })

    # 3. Polyesters: Diacid core + Diol spacer (linker = O)
    for cname, csmi in DIACID_CORES.items():
        for sname, ssmi in SPACERS.items():
            psmi = _couple_blocks(csmi, ssmi, linker="O")
            if psmi and psmi not in seen and psmi.count("*") == 2:
                seen.add(psmi)
                records.append({
                    "SMILES": psmi,
                    "Design_Class": "Polyester",
                    "Block_A": cname,
                    "Block_B": sname,
                })

    # 4. Poly(arylene ether)s / High-performance Polyethers: Aryl core + Diol spacer (linker = O)
    for cname, csmi in ARYL_CORES.items():
        for sname, ssmi in SPACERS.items():
            if cname.split("_")[0] == sname.split("_")[0]:
                continue
            psmi = _couple_blocks(csmi, ssmi, linker="O")
            if psmi and psmi not in seen and psmi.count("*") == 2:
                seen.add(psmi)
                records.append({
                    "SMILES": psmi,
                    "Design_Class": "Polyether",
                    "Block_A": cname,
                    "Block_B": sname,
                })

    df_virt = pd.DataFrame(records)
    # Compute SA Score & validate trimerization
    sa_scores = []
    valid_mask = []
    for smi in df_virt["SMILES"]:
        mono = Chem.MolFromSmiles(smi)
        tri = build_oligomer(smi, n_units=3, cap=True)
        capped = cap_psmiles(mono) if mono is not None else None
        sa = compute_sa_score(capped)
        if tri is not None and np.isfinite(sa):
            sa_scores.append(sa)
            valid_mask.append(True)
        else:
            sa_scores.append(np.nan)
            valid_mask.append(False)

    df_virt["SA_Score"] = sa_scores
    df_virt = df_virt[valid_mask].reset_index(drop=True)
    return df_virt


def compute_pareto_front(df: pd.DataFrame, tg_col: str = "Pred_Tg_K", sa_col: str = "SA_Score") -> np.ndarray:
    """Identify Pareto-optimal points maximizing tg_col and minimizing sa_col."""
    vals = df[[tg_col, sa_col]].values
    n = len(vals)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        # Point j dominates i if Tg_j >= Tg_i AND SA_j <= SA_i with at least one strict
        dom = (vals[:, 0] >= vals[i, 0]) & (vals[:, 1] <= vals[i, 1]) & (
            (vals[:, 0] > vals[i, 0]) | (vals[:, 1] < vals[i, 1])
        )
        if np.any(dom):
            is_pareto[i] = False
    return is_pareto
