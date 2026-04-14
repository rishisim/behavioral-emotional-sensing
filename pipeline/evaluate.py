"""
Evaluation framework for the combined emotional sensing pipeline.

Three evaluation strategies:
1. LOSO — Leave-One-Subject-Out on combined (or single-dataset) data
2. Cross-dataset — Train on one dataset, test on the other
3. Temporal split — Per-participant train/test on first 70% / last 30%

All strategies prevent participant leakage.
"""

import os
import time
from typing import Callable, Dict, List, Optional, Tuple, Union

import cloudpickle
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.preprocessing import StandardScaler

from .config import (
    PIPELINE_OUTPUT,
    TARGETS,
    RANDOM_STATE,
    DATASET_KEMOPHONE,
    DATASET_STUDENTLIFE,
    LOSO_N_SPLITS,
)


def log(msg):
    from datetime import datetime as dt
    print(f'[{dt.now().strftime("%H:%M:%S")}] {msg}', flush=True)


# ═══════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Compute binary classification metrics for a single fold.

    Args:
        y_true: Ground truth labels (0/1)
        y_pred: Predicted labels (0/1)
        y_prob: Predicted probability of positive class (optional)
    """
    metrics = {
        'n_samples': len(y_true),
        'n_pos': int((y_true == 1).sum()),
        'n_neg': int((y_true == 0).sum()),
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'mcc': matthews_corrcoef(y_true, y_pred),
    }

    pre, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary', pos_label=1, zero_division=0
    )
    metrics['precision'] = pre
    metrics['recall'] = rec
    metrics['f1_pos'] = f1

    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            metrics['auroc'] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics['auroc'] = np.nan
        try:
            metrics['auprc'] = average_precision_score(y_true, y_prob)
        except ValueError:
            metrics['auprc'] = np.nan
    else:
        metrics['auroc'] = np.nan
        metrics['auprc'] = np.nan

    return metrics


def aggregate_fold_metrics(fold_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate per-fold metrics into mean ± std."""
    if not fold_metrics:
        return {}

    keys = [k for k in fold_metrics[0].keys()
            if k not in ('n_samples', 'n_pos', 'n_neg', 'group', 'dataset')]
    result = {}

    for k in keys:
        raw = [m.get(k) for m in fold_metrics]
        values = [v for v in raw if isinstance(v, (int, float)) and not np.isnan(v)]
        if values:
            result[f'{k}_mean'] = np.mean(values)
            result[f'{k}_std'] = np.std(values)
        else:
            result[f'{k}_mean'] = np.nan
            result[f'{k}_std'] = np.nan

    result['n_folds'] = len(fold_metrics)
    result['n_samples_total'] = sum(m['n_samples'] for m in fold_metrics)

    return result


def print_metrics(metrics: Dict[str, float], title: str = ''):
    """Pretty-print aggregated metrics."""
    if title:
        print(f"\n{'='*55}")
        print(f"  {title}")
        print(f"{'='*55}")

    key_metrics = [
        ('balanced_accuracy', 'Balanced Accuracy'),
        ('f1_macro', 'F1 Macro'),
        ('mcc', 'MCC'),
        ('auroc', 'AUROC'),
        ('auprc', 'AUPRC'),
        ('precision', 'Precision'),
        ('recall', 'Recall'),
    ]

    for key, label in key_metrics:
        mean = metrics.get(f'{key}_mean', np.nan)
        std = metrics.get(f'{key}_std', np.nan)
        if not np.isnan(mean):
            print(f"  {label:20s}: {mean:.4f} ± {std:.4f}")

    n_folds = metrics.get('n_folds', 0)
    n_total = metrics.get('n_samples_total', 0)
    print(f"  {'Folds':20s}: {n_folds}")
    print(f"  {'Total samples':20s}: {n_total}")


# ═══════════════════════════════════════════════════════════════════════
# Strategy 1: LOSO / GroupKFold
# ═══════════════════════════════════════════════════════════════════════

def eval_loso(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    train_fn: Callable,
    n_splits: Optional[int] = None,
    normalize: bool = True,
    dataset_ids: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], List[Dict]]:
    """
    Run LOSO or GroupKFold cross-validation.

    Args:
        X: Feature matrix
        y: Binary labels
        groups: Participant IDs
        train_fn: function(X_train, y_train, X_test) -> (y_pred, y_prob)
        n_splits: None for LOSO, int for GroupKFold
        normalize: Whether to StandardScaler normalize features
        dataset_ids: Optional dataset indicator for per-dataset reporting

    Returns:
        (aggregated_metrics, per_fold_metrics)
    """
    if n_splits is None:
        splitter = LeaveOneGroupOut()
    else:
        splitter = GroupKFold(n_splits=n_splits)

    fold_metrics = []
    t0 = time.time()

    X_arr = X.values if isinstance(X, pd.DataFrame) else X

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X_arr, y, groups)):
        X_train, X_test = X_arr[train_idx], X_arr[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        if normalize:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        y_pred, y_prob = train_fn(X_train, y_train, X_test)
        m = compute_metrics(y_test, y_pred, y_prob)
        m['group'] = groups[test_idx[0]]

        if dataset_ids is not None:
            m['dataset'] = int(dataset_ids[test_idx[0]])

        fold_metrics.append(m)

        if (fold_idx + 1) % 20 == 0:
            elapsed = time.time() - t0
            log(f"    Fold {fold_idx + 1}: BAcc={m['balanced_accuracy']:.3f} "
                f"({elapsed:.0f}s elapsed)")

    elapsed = time.time() - t0
    agg = aggregate_fold_metrics(fold_metrics)
    log(f"    Done: {len(fold_metrics)} folds in {elapsed:.1f}s, "
        f"BAcc={agg.get('balanced_accuracy_mean', 0):.4f}")

    return agg, fold_metrics


def eval_loso_per_dataset(
    fold_metrics: List[Dict],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Split LOSO fold results by dataset and compute per-dataset metrics.

    Returns:
        (kemophone_metrics, studentlife_metrics)
    """
    k_folds = [m for m in fold_metrics if m.get('dataset') == DATASET_KEMOPHONE]
    s_folds = [m for m in fold_metrics if m.get('dataset') == DATASET_STUDENTLIFE]

    k_agg = aggregate_fold_metrics(k_folds) if k_folds else {}
    s_agg = aggregate_fold_metrics(s_folds) if s_folds else {}

    return k_agg, s_agg


# ═══════════════════════════════════════════════════════════════════════
# Strategy 2: Cross-dataset
# ═══════════════════════════════════════════════════════════════════════

def eval_cross_dataset(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    dataset_ids: np.ndarray,
    train_fn: Callable,
    normalize: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Cross-dataset evaluation: train on one dataset, test on the other.

    Returns:
        {
            'k_to_s': metrics (train K-EmoPhone, test StudentLife),
            's_to_k': metrics (train StudentLife, test K-EmoPhone),
        }
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    results = {}

    for train_ds, test_ds, name in [
        (DATASET_KEMOPHONE, DATASET_STUDENTLIFE, 'k_to_s'),
        (DATASET_STUDENTLIFE, DATASET_KEMOPHONE, 's_to_k'),
    ]:
        train_mask = dataset_ids == train_ds
        test_mask = dataset_ids == test_ds

        X_train, y_train = X_arr[train_mask], y[train_mask]
        X_test, y_test = X_arr[test_mask], y[test_mask]

        if normalize:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        log(f"  Cross-dataset {name}: train={len(y_train)}, test={len(y_test)}")

        y_pred, y_prob = train_fn(X_train, y_train, X_test)
        m = compute_metrics(y_test, y_pred, y_prob)
        results[name] = m

        log(f"    BAcc={m['balanced_accuracy']:.4f}, F1={m['f1_macro']:.4f}, "
            f"MCC={m['mcc']:.4f}")

    return results


# ═══════════════════════════════════════════════════════════════════════
# Strategy 3: Temporal split (per-participant)
# ═══════════════════════════════════════════════════════════════════════

def eval_temporal_split(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    train_fn: Callable,
    train_ratio: float = 0.7,
    normalize: bool = True,
    min_samples: int = 10,
) -> Tuple[Dict[str, float], List[Dict]]:
    """
    Per-participant temporal split: first `train_ratio` for training, rest for testing.

    This simulates personalized models: given a user's early data, predict future states.
    Note: Samples must be in chronological order within each participant.

    Returns:
        (aggregated_metrics, per_participant_metrics)
    """
    unique_groups = np.unique(groups)
    fold_metrics = []
    t0 = time.time()

    for gid in unique_groups:
        mask = groups == gid
        idx = np.where(mask)[0]

        if len(idx) < min_samples:
            continue

        split_point = int(len(idx) * train_ratio)
        if split_point < 3 or (len(idx) - split_point) < 3:
            continue

        train_idx = idx[:split_point]
        test_idx = idx[split_point:]

        X_arr = X.values if isinstance(X, pd.DataFrame) else X
        X_train, X_test = X_arr[train_idx], X_arr[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Need both classes in train set
        if len(np.unique(y_train)) < 2:
            continue

        if normalize:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        y_pred, y_prob = train_fn(X_train, y_train, X_test)
        m = compute_metrics(y_test, y_pred, y_prob)
        m['group'] = gid
        fold_metrics.append(m)

    elapsed = time.time() - t0
    agg = aggregate_fold_metrics(fold_metrics)
    log(f"    Temporal split: {len(fold_metrics)} participants in {elapsed:.1f}s, "
        f"BAcc={agg.get('balanced_accuracy_mean', 0):.4f}")

    return agg, fold_metrics


# ═══════════════════════════════════════════════════════════════════════
# Full evaluation runner
# ═══════════════════════════════════════════════════════════════════════

def run_all_evaluations(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    dataset_ids: np.ndarray,
    train_fn: Callable,
    model_name: str = 'model',
    target: str = 'stress',
    n_splits: Optional[int] = None,
) -> Dict[str, Dict]:
    """
    Run all three evaluation strategies and return results.

    Args:
        train_fn: function(X_train, y_train, X_test) -> (y_pred, y_prob)

    Returns:
        {
            'loso': {'overall': agg, 'kemophone': agg, 'studentlife': agg, 'folds': [...]},
            'cross_dataset': {'k_to_s': metrics, 's_to_k': metrics},
            'temporal': {'overall': agg, 'folds': [...]},
        }
    """
    log(f"Running evaluations for {model_name} on {target}")
    results = {}

    # Strategy 1: LOSO
    log(f"  Strategy 1: LOSO")
    loso_agg, loso_folds = eval_loso(
        X, y, groups, train_fn, n_splits=n_splits, dataset_ids=dataset_ids
    )
    k_agg, s_agg = eval_loso_per_dataset(loso_folds)

    results['loso'] = {
        'overall': loso_agg,
        'kemophone': k_agg,
        'studentlife': s_agg,
        'folds': loso_folds,
    }

    print_metrics(loso_agg, f'{model_name} / {target} / LOSO Overall')
    if k_agg:
        print_metrics(k_agg, f'{model_name} / {target} / LOSO K-EmoPhone')
    if s_agg:
        print_metrics(s_agg, f'{model_name} / {target} / LOSO StudentLife')

    # Strategy 2: Cross-dataset
    log(f"  Strategy 2: Cross-dataset")
    cross_results = eval_cross_dataset(X, y, groups, dataset_ids, train_fn)
    results['cross_dataset'] = cross_results

    for name, m in cross_results.items():
        direction = 'K-EmoPhone→StudentLife' if name == 'k_to_s' else 'StudentLife→K-EmoPhone'
        print(f"\n  {model_name} / {target} / {direction}")
        print(f"    BAcc={m['balanced_accuracy']:.4f}, F1={m['f1_macro']:.4f}, "
              f"MCC={m['mcc']:.4f}, AUROC={m.get('auroc', float('nan')):.4f}")

    # Strategy 3: Temporal
    log(f"  Strategy 3: Temporal split")
    temp_agg, temp_folds = eval_temporal_split(X, y, groups, train_fn)
    results['temporal'] = {'overall': temp_agg, 'folds': temp_folds}
    print_metrics(temp_agg, f'{model_name} / {target} / Temporal Split')

    return results


def save_results(results: Dict, model_name: str, target: str, strategy: str):
    """Save evaluation results to pipeline_output/eval/."""
    eval_dir = PIPELINE_OUTPUT / 'eval'
    os.makedirs(eval_dir, exist_ok=True)
    path = eval_dir / f'{model_name}_{strategy}_{target}.pkl'
    with open(path, 'wb') as f:
        cloudpickle.dump(results, f)
    log(f"Saved: {path}")
