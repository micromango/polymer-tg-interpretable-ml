import math
import os
import sys
import warnings
from collections import Counter
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

# Load RDKit built-in SA_Score (Ertl & Schuffenhauer, 2009)
_SA_DIR = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _SA_DIR not in sys.path:
    sys.path.append(_SA_DIR)
import sascorer  # noqa: E402

# Pre-compiled SMARTS patterns (fast and chemically accurate!)
_PAT_IMIDE_FAM = Chem.MolFromSmarts("[#6](=O)[#7][#6](=O)")  # matches aliphatic N and aromaticized n (e.g. PMDA/Kapton)
_PAT_AMIDE_FAM = Chem.MolFromSmarts("[#7X3;H1,H2][CX3](=O)[#6]")
_PAT_ESTER_FAM = Chem.MolFromSmarts("[#6][CX3](=O)[OX2][#6]")
_PAT_CARB_FAM = Chem.MolFromSmarts("[OX2][CX3](=O)[OX2]")
_PAT_ETHER_FAM = Chem.MolFromSmarts("[#6;!$([#6]=O)][OX2][#6;!$([#6]=O)]")
_PAT_AROM_FAM = Chem.MolFromSmarts("a")

# Keep original descriptor-feature SMARTS unchanged for PolyNorm reproducibility
_PAT_AMIDE = Chem.MolFromSmarts("[NX3][CX3](=O)")
_PAT_IMIDE = Chem.MolFromSmarts("[#6](=O)N([#6]=O)")
_PAT_ESTER = Chem.MolFromSmarts("[#6][CX3](=O)[OX2][#6]")


def canonicalize_psmiles(smi: str) -> Optional[str]:
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def empirical_formula_sig(psmiles: str) -> Tuple[Optional[Tuple[Tuple[int, int], ...]], int]:
    """Return reduced empirical heavy-atom formula signature and non-dummy heavy-atom count."""
    mol = Chem.MolFromSmiles(psmiles)
    if mol is None:
        return None, 0
    counts = Counter(a.GetAtomicNum() for a in mol.GetAtoms() if a.GetAtomicNum() > 0)
    if not counts:
        return None, 0
    g = math.gcd(*counts.values())
    return tuple(sorted((k, v // g) for k, v in counts.items())), sum(counts.values())


@lru_cache(maxsize=50000)
def cyclic_kmer_smiles(psmiles: str, k: int) -> str:
    """Build ring-closed k-mer canonical SMILES via Chem.molzip (invariant to repeat-unit cut points)."""
    mol = Chem.MolFromSmiles(psmiles)
    if mol is None:
        return ""
    d_idxs = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(d_idxs) != 2:
        return ""
    if k == 1 and len(Chem.GetShortestPath(mol, d_idxs[0], d_idxs[1])) < 5:
        return ""
    units = []
    for idx_u in range(k):
        m_u = Chem.Mol(mol)
        ds = [a for a in m_u.GetAtoms() if a.GetAtomicNum() == 0]
        ds[0].SetAtomMapNum(idx_u + 1)
        ds[1].SetAtomMapNum(((idx_u + 1) % k) + 1)
        units.append(m_u)
    try:
        combo = units[0]
        for m_u in units[1:]:
            combo = Chem.CombineMols(combo, m_u)
        cyc = Chem.molzip(combo)
        Chem.SanitizeMol(cyc)
        return Chem.MolToSmiles(cyc, canonical=True)
    except Exception:
        return ""


def are_periodic_equivalent(smi_a: str, na: int, smi_b: str, nb: int) -> bool:
    """Check whether two 2-star PSMILES define the same infinite periodic chain (cut-point & repeat-multiple invariant)."""
    if na == 0 or nb == 0:
        return False
    L = math.lcm(na, nb)
    ka, kb = L // na, L // nb
    if ka > 4 or kb > 4 or L > 120:
        return False
    if L < 3:
        ka *= 2
        kb *= 2
    ca, cb = cyclic_kmer_smiles(smi_a, ka), cyclic_kmer_smiles(smi_b, kb)
    if ca and cb and ca == cb:
        return True
    if (not ca or not cb) and ka <= 2 and kb <= 2:
        ca, cb = cyclic_kmer_smiles(smi_a, ka * 2), cyclic_kmer_smiles(smi_b, kb * 2)
        return bool(ca and cb and ca == cb)
    return False


def cyclic_repeat_unit_key(psmiles: str, n_units: int = 2) -> str:
    """Backwards-compatible ring-closed n-mer canonical SMILES helper."""
    canon = canonicalize_psmiles(psmiles)
    if canon is None:
        return ""
    for k_units in (n_units, 3):
        res = cyclic_kmer_smiles(canon, k_units)
        if res:
            return res
    return canon


def cap_psmiles(mol: Chem.Mol, cap_atomic_num: int = 6) -> Optional[Chem.Mol]:
    """Replace dummy attachment atoms (*) with methyl (C) or H for chemically valid scoring."""
    rw = Chem.RWMol(mol)
    for atom in rw.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomicNum(cap_atomic_num)
            atom.SetIsotope(0)
    try:
        capped = rw.GetMol()
        Chem.SanitizeMol(capped)
        return capped
    except Exception:
        rw2 = Chem.RWMol(mol)
        for atom in rw2.GetAtoms():
            if atom.GetAtomicNum() == 0:
                atom.SetAtomicNum(1)
                atom.SetIsotope(0)
        try:
            capped = rw2.GetMol()
            Chem.SanitizeMol(capped)
            return Chem.RemoveHs(capped)
        except Exception:
            return None


def _connect_two_units(mol_a: Chem.Mol, mol_b: Chem.Mol) -> Optional[Chem.Mol]:
    """Connect the second dummy atom of mol_a to the first dummy atom of mol_b."""
    dummies_a = [a.GetIdx() for a in mol_a.GetAtoms() if a.GetAtomicNum() == 0]
    dummies_b = [a.GetIdx() for a in mol_b.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies_a) < 2 or len(dummies_b) < 2:
        return None

    d_a, d_b = dummies_a[1], dummies_b[0]
    nbrs_a = mol_a.GetAtomWithIdx(d_a).GetNeighbors()
    nbrs_b = mol_b.GetAtomWithIdx(d_b).GetNeighbors()
    if len(nbrs_a) != 1 or len(nbrs_b) != 1:
        return None

    bond_a = mol_a.GetBondBetweenAtoms(d_a, nbrs_a[0].GetIdx())
    bond_b = mol_b.GetBondBetweenAtoms(d_b, nbrs_b[0].GetIdx())
    bond_type = bond_a.GetBondType()
    if bond_type != bond_b.GetBondType():
        bond_type = Chem.BondType.SINGLE

    n_a = mol_a.GetNumAtoms()
    combo = Chem.CombineMols(mol_a, mol_b)
    rw = Chem.RWMol(combo)

    anchor_a = nbrs_a[0].GetIdx()
    anchor_b = n_a + nbrs_b[0].GetIdx()
    rw.AddBond(anchor_a, anchor_b, bond_type)
    for idx in sorted([d_a, n_a + d_b], reverse=True):
        rw.RemoveAtom(idx)

    try:
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return out
    except Exception:
        return None


def build_oligomer(psmiles: str, n_units: int = 3, cap: bool = True) -> Optional[Chem.Mol]:
    """Build head-to-tail n-mer from linear 2-star PSMILES, restoring inter-unit junctions."""
    mono = Chem.MolFromSmiles(psmiles)
    if mono is None:
        return None
    dummies = [a.GetIdx() for a in mono.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 2:
        return cap_psmiles(mono) if cap else mono

    curr = mono
    for _ in range(n_units - 1):
        nxt = _connect_two_units(curr, mono)
        if nxt is None:
            return cap_psmiles(mono) if cap else mono
        curr = nxt
    return cap_psmiles(curr, cap_atomic_num=6) if cap else curr


def _backbone_extended_atoms(tri_u: Chem.Mol) -> set:
    """Return atom indices on the shortest backbone path between terminal '*' atoms plus any SSSR ring sharing >=2 atoms with that path."""
    dummies = [a.GetIdx() for a in tri_u.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 2:
        return set()
    bb = set(Chem.GetShortestPath(tri_u, dummies[0], dummies[1]))
    bb_ext = set(bb)
    for ring in tri_u.GetRingInfo().AtomRings():
        rset = set(ring)
        if len(rset & bb) >= 2:
            bb_ext |= rset
    return bb_ext


def classify_polymer_family(trimer_mol: Optional[Chem.Mol], psmiles: Optional[str] = None) -> str:
    """Priority-ordered operational structural classification across 10 polymer families.

    Requires main-chain (extended backbone-path) membership for Polyimide, Polyamide,
    Polyester/Polycarbonate, and Polyether linkages when ``psmiles`` is provided,
    preventing pendant side-chain groups (e.g., polymethacrylamides, poly(vinyl ethers),
    pendant phthalimides) from overriding the polymer backbone class.
    """
    if trimer_mol is None:
        return "Other_Hetero"

    tri_u = build_oligomer(psmiles, n_units=3, cap=False) if psmiles is not None else None
    bb_ext = _backbone_extended_atoms(tri_u) if tri_u is not None else set()

    if tri_u is not None and bb_ext:
        for m in tri_u.GetSubstructMatches(_PAT_IMIDE_FAM):
            if m[2] in bb_ext and (m[0] in bb_ext or m[3] in bb_ext):
                return "Polyimide"
        for m in tri_u.GetSubstructMatches(_PAT_AMIDE_FAM):
            if m[0] in bb_ext and m[1] in bb_ext:
                return "Polyamide"
        for m in tri_u.GetSubstructMatches(_PAT_ESTER_FAM):
            if m[1] in bb_ext and m[3] in bb_ext:
                return "Polyester"
        for m in tri_u.GetSubstructMatches(_PAT_CARB_FAM):
            if m[0] in bb_ext and m[1] in bb_ext and m[3] in bb_ext:
                return "Polyester"
    else:
        if trimer_mol.HasSubstructMatch(_PAT_IMIDE_FAM):
            return "Polyimide"
        if trimer_mol.HasSubstructMatch(_PAT_AMIDE_FAM):
            return "Polyamide"
        if trimer_mol.HasSubstructMatch(_PAT_ESTER_FAM):
            return "Polyester"

    atoms = {a.GetAtomicNum() for a in trimer_mol.GetAtoms()}
    if 9 in atoms:
        return "Fluoropolymer"
    if 14 in atoms:
        return "Polysiloxane_Other"

    if tri_u is not None and bb_ext:
        for m in tri_u.GetSubstructMatches(_PAT_ETHER_FAM):
            if m[0] in bb_ext and m[1] in bb_ext and m[2] in bb_ext:
                return "Polyether"
    elif trimer_mol.HasSubstructMatch(_PAT_ETHER_FAM):
        return "Polyether"

    if trimer_mol.HasSubstructMatch(_PAT_ESTER_FAM):
        return "Polyacrylate_Vinyl"
    if atoms.issubset({1, 6}):
        if trimer_mol.HasSubstructMatch(_PAT_AROM_FAM):
            return "Aromatic_Hydrocarbon"
        return "Vinyl_Polyolefin"
    if atoms.issubset({1, 6, 17, 35}):
        return "Vinyl_Polyolefin"
    return "Other_Hetero"


def get_murcko_scaffold(trimer_mol: Optional[Chem.Mol], mono_smi: str) -> str:
    mono = Chem.MolFromSmiles(mono_smi)
    capped = cap_psmiles(mono) if mono is not None else trimer_mol
    if capped is None:
        return "ACYCLIC"
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=capped, includeChirality=False)
        return scaf if scaf else "ACYCLIC"
    except Exception:
        return "ACYCLIC"


def compute_sa_score(mol: Optional[Chem.Mol]) -> float:
    if mol is None:
        return np.nan
    try:
        return float(sascorer.calculateScore(mol))
    except Exception:
        return np.nan


INTERPRETABLE_DESC_FUNCS = {
    "MolWt": Descriptors.MolWt,
    "HeavyAtomCount": Descriptors.HeavyAtomCount,
    "MolLogP": Descriptors.MolLogP,
    "TPSA": Descriptors.TPSA,
    "NumHDonors": Descriptors.NumHDonors,
    "NumHAcceptors": Descriptors.NumHAcceptors,
    "NumRotatableBonds": Descriptors.NumRotatableBonds,
    "RingCount": Descriptors.RingCount,
    "NumAromaticRings": Descriptors.NumAromaticRings,
    "NumAliphaticRings": Descriptors.NumAliphaticRings,
    "NumSaturatedRings": Descriptors.NumSaturatedRings,
    "NumHeteroatoms": Descriptors.NumHeteroatoms,
    "FractionCSP3": Descriptors.FractionCSP3,
    "MolMR": Descriptors.MolMR,
    "LabuteASA": Descriptors.LabuteASA,
    "BertzCT": Descriptors.BertzCT,
    "BalabanJ": Descriptors.BalabanJ,
    "HallKierAlpha": Descriptors.HallKierAlpha,
    "Kappa1": Descriptors.Kappa1,
    "Kappa2": Descriptors.Kappa2,
    "Kappa3": Descriptors.Kappa3,
    "Chi0v": Descriptors.Chi0v,
    "Chi1v": Descriptors.Chi1v,
    "Chi2v": Descriptors.Chi2v,
    "MaxPartialCharge": Descriptors.MaxPartialCharge,
    "MinPartialCharge": Descriptors.MinPartialCharge,
    "MaxAbsEStateIndex": Descriptors.MaxAbsEStateIndex,
    "MinEStateIndex": Descriptors.MinEStateIndex,
    "qed": Descriptors.qed,
}

# Fast, numerically stable RDKit 2D descriptor suite (excludes overflowing Ipc and O(N^3) BCUT2D on large trimers)
FAST_RDKIT_FUNCS = [
    (name, fn)
    for name, fn in Descriptors._descList
    if name not in {"Ipc", "AvgIpc"} and not name.startswith("BCUT2D")
]


def _extract_poly_norm_ratios(mol: Chem.Mol, n_repeat: float = 1.0) -> Dict[str, float]:
    """Size-independent polymer chain rigidity, polarity, and cohesive energy ratios."""
    dummy_count = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 0)
    heavy = max(mol.GetNumHeavyAtoms() - dummy_count, 1)

    aromatic_atoms = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    sp2_atoms = sum(1 for a in mol.GetAtoms() if a.GetHybridization() == Chem.rdchem.HybridizationType.SP2)
    ring_atoms = sum(1 for a in mol.GetAtoms() if a.IsInRing())
    halogen_atoms = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in {9, 17, 35, 53})
    n_o_atoms = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in {7, 8})
    amide_bonds = len(mol.GetSubstructMatches(_PAT_AMIDE))
    imide_rings = len(mol.GetSubstructMatches(_PAT_IMIDE))
    ester_bonds = len(mol.GetSubstructMatches(_PAT_ESTER))

    n_rot = Descriptors.NumRotatableBonds(mol)
    n_ring = Descriptors.RingCount(mol)
    n_hbd = Descriptors.NumHDonors(mol)
    n_hba = Descriptors.NumHAcceptors(mol)
    tpsa = Descriptors.TPSA(mol)
    mr = Descriptors.MolMR(mol)
    molwt = Descriptors.MolWt(mol)

    return {
        "RotatableBondRatio": n_rot / heavy,
        "RingAtomFraction": ring_atoms / heavy,
        "AromaticAtomRatio": aromatic_atoms / heavy,
        "SP2AtomRatio": sp2_atoms / heavy,
        "RingDensity": n_ring / heavy,
        "HBondDonorDensity": n_hbd / heavy,
        "HBondAcceptorDensity": n_hba / heavy,
        "HBondTotalDensity": (n_hbd + n_hba) / heavy,
        "TPSA_per_HeavyAtom": tpsa / heavy,
        "PolarAtomRatio": n_o_atoms / heavy,
        "HalogenRatio": halogen_atoms / heavy,
        "MolMR_per_HeavyAtom": mr / heavy,
        "MolWt_per_Unit": molwt / n_repeat,
        "AmideDensity": amide_bonds / heavy,
        "ImideDensity": imide_rings / heavy,
        "EsterDensity": ester_bonds / heavy,
        "RigidityIndex": (ring_atoms + 0.5 * sp2_atoms) / (heavy + n_rot + 1.0),
    }


def _full_rdkit_chunk(smiles_chunk: List[str], as_trimer: bool, n_units: int = 3) -> Tuple[List[Dict], List[Dict]]:
    """Worker computing full RDKit 2D descriptors + PolyNorm ratios in one pass per chunk."""
    rdkit_rows = []
    pn_rows = []
    for smi in smiles_chunk:
        mol = build_oligomer(smi, n_units=n_units, cap=True) if as_trimer else Chem.MolFromSmiles(smi)
        feat = {}
        for name, fn in FAST_RDKIT_FUNCS:
            try:
                val = float(fn(mol))
                feat[name] = val if (np.isfinite(val) and abs(val) < 1e12) else np.nan
            except Exception:
                feat[name] = np.nan
        rdkit_rows.append(feat)
        if as_trimer:
            pn_rows.append(_extract_poly_norm_ratios(mol, n_repeat=float(n_units)))
    return rdkit_rows, pn_rows


def extract_rdkit_parallel(
    smiles_list: List[str], as_trimer: bool = True, n_units: int = 3, n_jobs: int = -1
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Parallelized RDKit 2D + PolyNorm extractor (10-15x faster than single-core)."""
    n = len(smiles_list)
    n_chunks = min(max(os.cpu_count() or 4, 4) * 2, max(n // 50, 1))
    chunks = [smiles_list[i::n_chunks] for i in range(n_chunks)]
    idx_chunks = [list(range(i, n, n_chunks)) for i in range(n_chunks)]

    res = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_full_rdkit_chunk)(ch, as_trimer, n_units) for ch in chunks
    )

    rdkit_all = [None] * n
    pn_all = [None] * n if as_trimer else None
    for idxs, (r_rows, p_rows) in zip(idx_chunks, res):
        for i_orig, r_row in zip(idxs, r_rows):
            rdkit_all[i_orig] = r_row
        if as_trimer:
            for i_orig, p_row in zip(idxs, p_rows):
                pn_all[i_orig] = p_row

    df_rd = pd.DataFrame(rdkit_all).replace([np.inf, -np.inf], np.nan)
    df_pn = pd.DataFrame(pn_all).replace([np.inf, -np.inf], np.nan) if as_trimer else None
    return df_rd, df_pn


def build_interpretable_from_full(df_rd_trimer: pd.DataFrame, df_pn_trimer: pd.DataFrame, n_repeat: float = 3.0) -> pd.DataFrame:
    """Slice and unit-normalize the 46 physically interpretable descriptors directly from already-computed Trimer RDKit + PolyNorm."""
    keep_rd = [c for c in INTERPRETABLE_DESC_FUNCS.keys() if c in df_rd_trimer.columns]
    df_int = df_rd_trimer[keep_rd].copy()
    for extensive in [
        "MolWt", "HeavyAtomCount", "TPSA", "NumHDonors", "NumHAcceptors",
        "NumRotatableBonds", "RingCount", "NumAromaticRings", "NumAliphaticRings",
        "NumSaturatedRings", "NumHeteroatoms", "MolMR", "LabuteASA",
        "Kappa1", "Kappa2", "Kappa3", "Chi0v", "Chi1v", "Chi2v",
    ]:
        if extensive in df_int.columns:
            df_int[extensive] = df_int[extensive] / n_repeat
    return pd.concat([df_int.reset_index(drop=True), df_pn_trimer.reset_index(drop=True)], axis=1)


def extract_fingerprints(mols: List[Chem.Mol], n_bits: int = 1024, radius: int = 2) -> Tuple[np.ndarray, List]:
    """Extract Morgan ECFP4 (1024-bit) + MACCS keys (167-bit) concatenated array + RDKit bitvects."""
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fps_rdkit = []
    arr_list = []
    for mol in mols:
        fp_m = mgen.GetFingerprint(mol)
        fps_rdkit.append(fp_m)
        arr_m = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp_m, arr_m)

        fp_maccs = MACCSkeys.GenMACCSKeys(mol)
        arr_maccs = np.zeros((167,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp_maccs, arr_maccs)

        arr_list.append(np.concatenate([arr_m, arr_maccs]))
    return np.vstack(arr_list), fps_rdkit


def clean_feature_matrix(
    X_train: pd.DataFrame, X_other_list: List[pd.DataFrame]
) -> Tuple[pd.DataFrame, List[pd.DataFrame], List[str]]:
    """Drop all-NaN or zero-variance columns (fit on train only!) and median-impute."""
    medians = X_train.median(numeric_only=True)
    X_tr = X_train.fillna(medians).fillna(0.0)
    stds = X_tr.std(axis=0)
    keep_cols = stds[stds > 1e-8].index.tolist()
    X_tr = X_tr[keep_cols]

    cleaned_others = []
    for Xo in X_other_list:
        Xo_c = Xo[keep_cols].fillna(medians[keep_cols]).fillna(0.0)
        cleaned_others.append(Xo_c)
    return X_tr, cleaned_others, keep_cols
