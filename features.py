"""
Molecular fingerprint feature extraction.

Computes and concatenates multiple fingerprint types:
  - ECFP (Extended Connectivity, radius 2 and 3)
  - MACCS keys (166-bit substructure keys)
  - RDKit 2D physicochemical descriptors
"""

import logging

import numpy as np
from rdkit import Chem, RDLogger
from skfp.fingerprints import ECFPFingerprint, MACCSFingerprint, PatternFingerprint
from skfp.preprocessing import MolFromSmilesTransformer
from rdkit.Chem import Descriptors

# Suppress RDKit warnings for cleaner output
RDLogger.logger().setLevel(RDLogger.ERROR)
log = logging.getLogger(__name__)


# Fixed list of RDKit 2D descriptors to compute
DESCRIPTOR_LIST = [
    ("MolWt", Descriptors.MolWt),
    ("MolLogP", Descriptors.MolLogP),
    ("TPSA", Descriptors.TPSA),
    ("NumHAcceptors", Descriptors.NumHAcceptors),
    ("NumHDonors", Descriptors.NumHDonors),
    ("NumRotatableBonds", Descriptors.NumRotatableBonds),
    ("NumAromaticRings", Descriptors.NumAromaticRings),
    ("NumHeavyAtoms", Descriptors.HeavyAtomCount),
    ("RingCount", Descriptors.RingCount),
    ("FractionCSP3", Descriptors.FractionCSP3),
    ("NumValenceElectrons", Descriptors.NumValenceElectrons),
    ("NumRadicalElectrons", Descriptors.NumRadicalElectrons),
    ("BertzCT", Descriptors.BertzCT),
    ("HallKierAlpha", Descriptors.HallKierAlpha),
    ("LabuteASA", Descriptors.LabuteASA),
]


def compute_rdkit_descriptors(smiles_list: list[str]) -> np.ndarray:
    """Compute a set of RDKit 2D physicochemical descriptors for each molecule."""
    n = len(smiles_list)
    n_desc = len(DESCRIPTOR_LIST)
    result = np.zeros((n, n_desc), dtype=np.float32)

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            result[i, :] = np.nan
            continue
        for j, (name, func) in enumerate(DESCRIPTOR_LIST):
            try:
                result[i, j] = func(mol)
            except Exception:
                result[i, j] = np.nan

    # Replace NaN with column medians
    for j in range(n_desc):
        col = result[:, j]
        mask = np.isnan(col)
        if mask.any():
            median_val = np.nanmedian(col)
            result[mask, j] = median_val

    return result


def compute_fingerprints(smiles_list: list[str], n_jobs: int = -1) -> np.ndarray:
    """
    Compute concatenated fingerprint features from SMILES strings.

    Returns:
        Feature matrix of shape (n_molecules, n_features).
        ECFP4(1024) + ECFP6(1024) + MACCS(167) + RDKit descriptors(15) = 2230 features
    """
    log.info(f"Converting {len(smiles_list)} SMILES to molecules...")
    mol_transformer = MolFromSmilesTransformer()
    mols = mol_transformer.transform(smiles_list)

    # ECFP4 - radius 2, 1024 bits
    log.info("Computing ECFP4 (radius=2, 1024 bits)...")
    ecfp4 = ECFPFingerprint(fp_size=1024, radius=2, n_jobs=n_jobs)
    fp_ecfp4 = ecfp4.transform(mols)

    # ECFP6 - radius 3, 1024 bits
    log.info("Computing ECFP6 (radius=3, 1024 bits)...")
    ecfp6 = ECFPFingerprint(fp_size=1024, radius=3, n_jobs=n_jobs)
    fp_ecfp6 = ecfp6.transform(mols)

    # MACCS keys - 167 bits
    log.info("Computing MACCS keys...")
    maccs = MACCSFingerprint(n_jobs=n_jobs)
    fp_maccs = maccs.transform(mols)


    # Pattern fingerprint - 2048 bits (optional, can be commented out if not needed)
    log.info("Computing Pattern fingerprint (2048 bits)...")
    pattern = PatternFingerprint(fp_size=2048, n_jobs=n_jobs)
    fp_pattern = pattern.transform(mols)

    # RDKit 2D descriptors
    log.info("Computing RDKit 2D descriptors...")
    desc = compute_rdkit_descriptors(smiles_list)

    # Concatenate all features
    features = np.hstack([
        fp_ecfp4.astype(np.float32),
        fp_ecfp6.astype(np.float32),
        fp_maccs.astype(np.float32),
        fp_pattern.astype(np.float32),
        desc,
    ])
    log.info(f"Final feature matrix: {features.shape}")
    return features
