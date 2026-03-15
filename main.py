"""
Phase 1: Molecular Fingerprints + LightGBM for ChEBI Ontology Prediction.

Pipeline:
  1. Load train/test data from parquet files
  2. Extract molecular fingerprints (ECFP, MACCS, RDKit descriptors)
  3. Split train into train/val (90/10 stratified)
  4. Train one LightGBM classifier per class
  5. Tune per-class decision thresholds on validation set
  6. Predict on test set and generate submission parquet
"""

import argparse
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from features import compute_fingerprints

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(train_path: str, test_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and test parquet files."""
    df_train = pd.read_parquet(train_path)
    df_test = pd.read_parquet(test_path)
    log.info(f"Train: {df_train.shape[0]} samples, Test: {df_test.shape[0]} samples")
    return df_train, df_test


def split_train_val(
    df: pd.DataFrame, val_fraction: float = 0.1, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split training data into train/val sets with stratification on the most common class."""
    # Stratify on the first (most general) class column as a simple proxy
    class_cols = [c for c in df.columns if c.startswith("class_")]
    stratify_col = df[class_cols[0]]

    df_train, df_val = train_test_split(
        df, test_size=val_fraction, random_state=seed, stratify=stratify_col
    )
    log.info(f"Train split: {len(df_train)}, Val split: {len(df_val)}")
    return df_train, df_val


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_per_class_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_names: list[str],
    n_jobs: int = -1,
) -> list[lgb.Booster]:
    """Train one LightGBM binary classifier per class."""
    models = []
    n_classes = y_train.shape[1]

    for i in tqdm(range(n_classes), desc="Training classifiers"):
        y_col = y_train[:, i]
        n_pos = y_col.sum()
        n_neg = len(y_col) - n_pos

        # Handle degenerate classes: all positive or all negative
        if n_pos == 0 or n_neg == 0:
            models.append(None)  # constant predictor, handled in predict
            continue

        # Handle class imbalance via scale_pos_weight
        scale = n_neg / n_pos

        train_data = lgb.Dataset(X_train, label=y_col)

        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "scale_pos_weight": scale,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "verbose": -1,
            "n_jobs": n_jobs,
            "seed": 42,
        }

        booster = lgb.train(
            params, train_data, num_boost_round=300,
        )
        models.append(booster)

    log.info(f"Trained {len(models)} classifiers")
    return models


def predict_probabilities(
    models: list[lgb.Booster | None],
    X: np.ndarray,
    y_train: np.ndarray | None = None,
) -> np.ndarray:
    """Get probability predictions from all per-class models.

    For degenerate classes (model=None), predict the training prevalence.
    """
    probs = np.zeros((X.shape[0], len(models)))
    for i, model in enumerate(models):
        if model is None:
            # Constant class: predict training prevalence (0.0 or 1.0)
            if y_train is not None:
                probs[:, i] = y_train[:, i].mean()
            else:
                probs[:, i] = 0.5
        else:
            probs[:, i] = model.predict(X)
    return probs


# ---------------------------------------------------------------------------
# Threshold tuning
# ---------------------------------------------------------------------------

def tune_thresholds(
    y_true: np.ndarray, y_probs: np.ndarray, grid_steps: int = 51
) -> np.ndarray:
    """Find the optimal decision threshold per class to maximize F1."""
    n_classes = y_true.shape[1]
    thresholds = np.full(n_classes, 0.5)
    candidates = np.linspace(0.1, 0.9, grid_steps)

    for i in range(n_classes):
        best_f1 = -1.0
        best_t = 0.5
        for t in candidates:
            preds = (y_probs[:, i] >= t).astype(int)
            score = f1_score(y_true[:, i], preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = t
        thresholds[i] = best_t

    log.info(
        f"Thresholds — mean: {thresholds.mean():.3f}, "
        f"min: {thresholds.min():.3f}, max: {thresholds.max():.3f}"
    )
    return thresholds


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute macro-averaged F1 and per-class statistics."""
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    per_class = [
        f1_score(y_true[:, i], y_pred[:, i], zero_division=0)
        for i in range(y_true.shape[1])
    ]
    return {
        "macro_f1": macro_f1,
        "per_class_f1_mean": np.mean(per_class),
        "per_class_f1_std": np.std(per_class),
        "per_class_f1_min": np.min(per_class),
        "n_perfect_classes": sum(1 for f in per_class if f == 1.0),
        "n_zero_classes": sum(1 for f in per_class if f == 0.0),
    }


# ---------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------

def create_submission(
    mol_ids: pd.Series,
    smiles: pd.Series,
    y_pred: np.ndarray,
    class_names: list[str],
    output_path: str,
) -> None:
    """Create a parquet submission file."""
    df = pd.DataFrame(y_pred, columns=class_names)
    df.insert(0, "mol_id", mol_ids.values)
    df.insert(1, "SMILES", smiles.values)
    df.to_parquet(output_path, index=False)
    log.info(f"Submission saved to {output_path} ({len(df)} rows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 1: Fingerprints + LightGBM")
    parser.add_argument("--train", default="chebi_dataset_train.parquet")
    parser.add_argument("--test", default="chebi_dataset_test_empty.parquet")
    parser.add_argument("--output", default="submission.parquet")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    # --- Load data ---
    df_train_full, df_test = load_data(args.train, args.test)

    class_cols = [c for c in df_train_full.columns if c.startswith("class_")]
    log.info(f"Predicting {len(class_cols)} classes")

    # --- Train/val split ---
    df_train, df_val = split_train_val(df_train_full, val_fraction=args.val_fraction)

    # --- Feature extraction ---
    log.info("Computing fingerprints for train set...")
    X_train = compute_fingerprints(df_train["SMILES"].tolist(), n_jobs=args.n_jobs)
    y_train = df_train[class_cols].values

    log.info("Computing fingerprints for validation set...")
    X_val = compute_fingerprints(df_val["SMILES"].tolist(), n_jobs=args.n_jobs)
    y_val = df_val[class_cols].values

    log.info(f"Feature matrix shape: {X_train.shape}")

    # --- Train models ---
    models = train_per_class_models(X_train, y_train, class_cols, n_jobs=args.n_jobs)

    # --- Tune thresholds on validation set ---
    val_probs = predict_probabilities(models, X_val, y_train)
    thresholds = tune_thresholds(y_val, val_probs)

    # --- Evaluate on validation set ---
    val_preds = (val_probs >= thresholds).astype(int)
    metrics = evaluate(y_val, val_preds)
    log.info(f"Validation results: {metrics}")

    # --- Retrain on full training data ---
    log.info("Retraining on full training data...")
    X_train_full = compute_fingerprints(
        df_train_full["SMILES"].tolist(), n_jobs=args.n_jobs
    )
    y_train_full = df_train_full[class_cols].values
    models = train_per_class_models(
        X_train_full, y_train_full, class_cols, n_jobs=args.n_jobs
    )

    # --- Predict on test set ---
    log.info("Computing fingerprints for test set...")
    X_test = compute_fingerprints(df_test["SMILES"].tolist(), n_jobs=args.n_jobs)

    test_probs = predict_probabilities(models, X_test, y_train_full)
    test_preds = (test_probs >= thresholds).astype(int)

    # --- Generate submission ---
    create_submission(
        df_test["mol_id"], df_test["SMILES"], test_preds, class_cols, args.output
    )

    log.info("Done!")


if __name__ == "__main__":
    main()
