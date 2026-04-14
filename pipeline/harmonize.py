"""
Harmonize K-EmoPhone and StudentLife feature matrices into a combined dataset.

Two merge strategies:
1. SHARED: Only features with exact column name matches (98 features from CAE, CHG, SCR, ESM)
2. EXTENDED: Union of all features (dataset-specific features filled with 0 for the other dataset)

Both strategies add a binary `dataset` indicator column.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cloudpickle
import numpy as np
import pandas as pd

from .config import (
    KEMOPHONE_INTERMEDIATE,
    PIPELINE_OUTPUT,
    TARGETS,
    DATASET_KEMOPHONE,
    DATASET_STUDENTLIFE,
)


def log(msg):
    from datetime import datetime as dt
    print(f'[{dt.now().strftime("%H:%M:%S")}] {msg}', flush=True)


def _load_kemophone(target: str) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load K-EmoPhone extracted features from intermediate pickle."""
    path = KEMOPHONE_INTERMEDIATE / f'{target}.pkl'
    if not path.exists():
        raise FileNotFoundError(f"K-EmoPhone data not found: {path}")

    with open(path, 'rb') as f:
        X, y, groups, t_norm, date_times = cloudpickle.load(f)

    return X, y, groups


def _load_studentlife(target: str) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load StudentLife extracted features from pipeline_output pickle."""
    path = PIPELINE_OUTPUT / f'studentlife_{target}.pkl'
    if not path.exists():
        raise FileNotFoundError(
            f"StudentLife data not found: {path}. "
            f"Run `python -m pipeline.studentlife_extract` first."
        )

    with open(path, 'rb') as f:
        X, y, groups, timestamps = cloudpickle.load(f)

    return X, y, groups


def _find_shared_columns(k_cols: pd.Index, s_cols: pd.Index) -> List[str]:
    """Find columns present in both datasets, sorted."""
    return sorted(set(k_cols) & set(s_cols))


# K-EmoPhone wearable-only feature prefixes (smartwatch sensors)
# These are not available from phone-only sensing
WEARABLE_PREFIXES = [
    'PPG',      # Photoplethysmography (HR from watch)
    'EDA',      # Electrodermal activity (watch)
    'SKT',      # Skin temperature (watch)
    'ACC_W',    # Watch accelerometer
    'GYR_W',    # Watch gyroscope
    'BVP',      # Blood volume pulse
    'IBI',      # Inter-beat interval
    'TMP',      # Temperature sensor
    'HRV',      # Heart rate variability
]

# Features that use self-report history (not available at inference)
SELF_REPORT_PREFIXES = ['ESM#LIK']


def _filter_disallowed_features(X: pd.DataFrame) -> pd.DataFrame:
    """Remove wearable-only and self-report history features."""
    drop_cols = []
    for col in X.columns:
        # Check wearable prefixes
        for prefix in WEARABLE_PREFIXES:
            if col.startswith(prefix + '#') or col.startswith(prefix + '_'):
                drop_cols.append(col)
                break
        else:
            # Check self-report prefixes
            for prefix in SELF_REPORT_PREFIXES:
                if col.startswith(prefix):
                    drop_cols.append(col)
                    break
    if drop_cols:
        X = X.drop(columns=drop_cols)
    return X


def harmonize(
    target: str,
    strategy: str = 'shared',
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """
    Merge K-EmoPhone and StudentLife features into a single dataset.

    Args:
        target: 'stress', 'valence', or 'arousal'
        strategy: 'shared' (intersection of features) or 'extended' (union, fill 0)

    Returns:
        (X, y, groups, dataset_ids)
        - X: pd.DataFrame of shape (n_samples, n_features)
        - y: np.ndarray of shape (n_samples,), binary labels
        - groups: np.ndarray of shape (n_samples,), participant IDs
        - dataset_ids: np.ndarray of shape (n_samples,), 0=K-EmoPhone, 1=StudentLife
    """
    log(f"Harmonizing '{target}' with strategy='{strategy}'")

    # Load both datasets
    X_k, y_k, groups_k = _load_kemophone(target)
    X_s, y_s, groups_s = _load_studentlife(target)

    # Filter out wearable-only and self-report history features
    n_k_before = X_k.shape[1]
    n_s_before = X_s.shape[1]
    X_k = _filter_disallowed_features(X_k)
    X_s = _filter_disallowed_features(X_s)

    log(f"  K-EmoPhone:  {X_k.shape[0]} samples, {X_k.shape[1]} features "
        f"(filtered {n_k_before - X_k.shape[1]} wearable/self-report), "
        f"{len(np.unique(groups_k))} participants")
    log(f"  StudentLife: {X_s.shape[0]} samples, {X_s.shape[1]} features "
        f"(filtered {n_s_before - X_s.shape[1]} wearable/self-report), "
        f"{len(np.unique(groups_s))} participants")

    # Dataset indicator arrays
    ds_k = np.full(len(y_k), DATASET_KEMOPHONE, dtype=np.int8)
    ds_s = np.full(len(y_s), DATASET_STUDENTLIFE, dtype=np.int8)

    if strategy == 'shared':
        shared_cols = _find_shared_columns(X_k.columns, X_s.columns)
        log(f"  Shared columns: {len(shared_cols)}")

        X_k_sub = X_k[shared_cols].copy()
        X_s_sub = X_s[shared_cols].copy()

        X = pd.concat([X_k_sub, X_s_sub], axis=0, ignore_index=True)

    elif strategy == 'extended':
        # Union of all columns, fill missing with 0
        all_cols = sorted(set(X_k.columns) | set(X_s.columns))
        log(f"  Extended columns: {len(all_cols)}")

        X_k_ext = X_k.reindex(columns=all_cols, fill_value=0.0)
        X_s_ext = X_s.reindex(columns=all_cols, fill_value=0.0)

        X = pd.concat([X_k_ext, X_s_ext], axis=0, ignore_index=True)

    else:
        raise ValueError(f"Unknown strategy: {strategy}. Use 'shared' or 'extended'.")

    y = np.concatenate([y_k, y_s])
    groups = np.concatenate([groups_k, groups_s])
    dataset_ids = np.concatenate([ds_k, ds_s])

    # Add dataset indicator as a feature and defragment
    X = X.copy()
    X['DATASET'] = dataset_ids.astype(np.float32)

    # Fill any remaining NaN and ensure float32
    X = X.fillna(0.0)
    X = X.astype(np.float32)

    log(f"  Combined: {X.shape[0]} samples, {X.shape[1]} features, "
        f"{len(np.unique(groups))} participants")
    log(f"  Class balance: {np.mean(y):.3f} (fraction positive)")

    return X, y, groups, dataset_ids


def harmonize_all(strategy: str = 'shared') -> Dict[str, Tuple]:
    """Harmonize all targets and save to pipeline_output/."""
    os.makedirs(PIPELINE_OUTPUT, exist_ok=True)
    results = {}

    for target in TARGETS:
        out_path = PIPELINE_OUTPUT / f'combined_{strategy}_{target}.pkl'
        if out_path.exists():
            log(f"Checkpoint found: {out_path}. Loading.")
            with open(out_path, 'rb') as f:
                results[target] = cloudpickle.load(f)
            continue

        X, y, groups, dataset_ids = harmonize(target, strategy)
        result = (X, y, groups, dataset_ids)

        with open(out_path, 'wb') as f:
            cloudpickle.dump(result, f)
        log(f"Saved: {out_path} ({os.path.getsize(out_path) / 1024:.0f} KB)")

        results[target] = result

    return results


def print_summary(strategy: str = 'shared'):
    """Print summary of harmonized datasets."""
    for target in TARGETS:
        path = PIPELINE_OUTPUT / f'combined_{strategy}_{target}.pkl'
        if not path.exists():
            print(f"\n{target}: not yet harmonized")
            continue

        with open(path, 'rb') as f:
            X, y, groups, dataset_ids = cloudpickle.load(f)

        n_k = (dataset_ids == DATASET_KEMOPHONE).sum()
        n_s = (dataset_ids == DATASET_STUDENTLIFE).sum()
        g_k = len(np.unique(groups[dataset_ids == DATASET_KEMOPHONE]))
        g_s = len(np.unique(groups[dataset_ids == DATASET_STUDENTLIFE]))

        print(f"\n{'='*55}")
        print(f"  {target.upper()} ({strategy})")
        print(f"{'='*55}")
        print(f"  Features:        {X.shape[1]}")
        print(f"  K-EmoPhone:      {n_k} samples, {g_k} participants")
        print(f"  StudentLife:     {n_s} samples, {g_s} participants")
        print(f"  Total:           {len(y)} samples, {len(np.unique(groups))} participants")
        print(f"  HIGH (1):        {(y == 1).sum()} ({100 * (y == 1).mean():.1f}%)")
        print(f"  LOW (0):         {(y == 0).sum()} ({100 * (y == 0).mean():.1f}%)")


if __name__ == '__main__':
    harmonize_all('shared')
    harmonize_all('extended')
    print_summary('shared')
    print_summary('extended')
