"""
Baseline models for the combined emotional sensing pipeline.

Models: LightGBM (Optuna-tuned), XGBoost, CatBoost, Random Forest.
Each is evaluated with LOSO, cross-dataset, and temporal split strategies.
"""

import os
import warnings
import time
from typing import Callable, Dict, Optional, Tuple

import cloudpickle
import numpy as np
import pandas as pd
import optuna

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_fscore_support
from imblearn.over_sampling import SMOTE, SMOTENC

from .config import (
    PIPELINE_OUTPUT,
    TARGETS,
    RANDOM_STATE,
    OPTUNA_TRIALS,
    LOSO_N_SPLITS,
)
from .evaluate import (
    log,
    eval_loso,
    eval_cross_dataset,
    eval_temporal_split,
    run_all_evaluations,
    print_metrics,
    save_results,
)
from .harmonize import harmonize

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore')


# ═══════════════════════════════════════════════════════════════════════
# Feature selection + SMOTE helpers
# ═══════════════════════════════════════════════════════════════════════

def select_features(X_train, y_train, X_test):
    """L1-based feature selection via LinearSVC."""
    selector = SelectFromModel(
        estimator=LinearSVC(
            penalty='l1', loss='squared_hinge', dual=False,
            tol=1e-3, C=1e-2, max_iter=5000, random_state=RANDOM_STATE
        ), threshold=1e-5
    ).fit(X_train, y_train)

    mask = selector.get_support()
    if mask.sum() < 5:
        return X_train, X_test

    if isinstance(X_train, pd.DataFrame):
        return X_train[X_train.columns[mask]], X_test[X_test.columns[mask]]
    return X_train[:, mask], X_test[:, mask]


def smote_oversample(X_train, y_train):
    """Apply SMOTE oversampling if class imbalance exists."""
    if len(np.unique(y_train)) < 2:
        return X_train, y_train

    n_min = min(np.bincount(y_train.astype(int)))
    if n_min < 6:
        return X_train, y_train

    try:
        sampler = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(5, n_min - 1))
        return sampler.fit_resample(X_train, y_train)
    except Exception:
        return X_train, y_train


# ═══════════════════════════════════════════════════════════════════════
# Optuna tuning
# ═══════════════════════════════════════════════════════════════════════

def tune_lgbm(X, y, n_trials=25):
    """Tune LightGBM using 5-fold stratified CV on the full dataset."""
    log(f"  Optuna: tuning LightGBM with {n_trials} trials...")

    def objective(trial):
        params = {
            'objective': 'binary', 'metric': 'binary_logloss', 'verbosity': -1,
            'random_state': RANDOM_STATE,
            'n_estimators': trial.suggest_int('n_estimators', 100, 800),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'num_leaves': trial.suggest_int('num_leaves', 16, 128),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 80),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-6, 5.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-6, 5.0, log=True),
        }
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        X_arr = X.values if isinstance(X, pd.DataFrame) else X
        scores = []
        for ti, vi in cv.split(X_arr, y):
            m = LGBMClassifier(**params)
            m.fit(X_arr[ti], y[ti])
            pred = m.predict(X_arr[vi])
            _, _, f1, _ = precision_recall_fscore_support(
                y[vi], pred, average='macro', zero_division=0
            )
            scores.append(f1)
        return np.mean(scores)

    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    best.update({
        'objective': 'binary', 'metric': 'binary_logloss',
        'verbosity': -1, 'random_state': RANDOM_STATE,
    })
    log(f"  Optuna: best F1={study.best_value:.3f}")
    return best


# ═══════════════════════════════════════════════════════════════════════
# Model-specific train functions
# ═══════════════════════════════════════════════════════════════════════

def make_lgbm_train_fn(lgbm_params: dict) -> Callable:
    """Create a LightGBM train function with given params."""
    def train_fn(X_train, y_train, X_test):
        X_train, y_train = smote_oversample(X_train, y_train)
        model = LGBMClassifier(**lgbm_params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        return y_pred, y_prob
    return train_fn


def make_xgboost_train_fn() -> Callable:
    """Create an XGBoost train function."""
    def train_fn(X_train, y_train, X_test):
        X_train, y_train = smote_oversample(X_train, y_train)
        n_pos = (y_train == 1).sum()
        n_neg = (y_train == 0).sum()
        scale = n_neg / max(n_pos, 1)

        model = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=scale,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            verbosity=0,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        return y_pred, y_prob
    return train_fn


def make_catboost_train_fn() -> Callable:
    """Create a CatBoost train function."""
    def train_fn(X_train, y_train, X_test):
        from sklearn.model_selection import StratifiedShuffleSplit

        model = CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.05,
            auto_class_weights='Balanced',
            early_stopping_rounds=30,
            verbose=0,
            random_seed=RANDOM_STATE,
        )

        try:
            sss = StratifiedShuffleSplit(
                n_splits=1, test_size=0.15, random_state=RANDOM_STATE
            )
            ti, vi = next(sss.split(X_train, y_train))
            model.fit(X_train[ti], y_train[ti],
                      eval_set=(X_train[vi], y_train[vi]))
        except Exception:
            model.fit(X_train, y_train)

        y_pred = model.predict(X_test).astype(int)
        y_prob = model.predict_proba(X_test)[:, 1]
        return y_pred, y_prob
    return train_fn


def make_rf_train_fn() -> Callable:
    """Create a Random Forest train function."""
    def train_fn(X_train, y_train, X_test):
        X_train, y_train = smote_oversample(X_train, y_train)
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        return y_pred, y_prob
    return train_fn


def make_logreg_train_fn() -> Callable:
    """Create a Logistic Regression train function (simple baseline)."""
    def train_fn(X_train, y_train, X_test):
        model = LogisticRegression(
            C=1.0,
            class_weight='balanced',
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        return y_pred, y_prob
    return train_fn


# ═══════════════════════════════════════════════════════════════════════
# Main runner
# ═══════════════════════════════════════════════════════════════════════

def run_baselines(
    targets: list = None,
    strategy: str = 'shared',
    models: list = None,
    n_splits: int = None,
):
    """
    Run all baseline models across all targets and evaluation strategies.

    Args:
        targets: List of targets to evaluate (default: all)
        strategy: 'shared' or 'extended' feature set
        models: List of model names to run (default: all)
        n_splits: None for LOSO, int for GroupKFold
    """
    if targets is None:
        targets = TARGETS
    if models is None:
        models = ['logreg', 'rf', 'xgboost', 'catboost', 'lgbm']
    if n_splits is None:
        n_splits = LOSO_N_SPLITS

    all_results = {}

    for target in targets:
        log(f"\n{'='*60}")
        log(f"TARGET: {target} (strategy={strategy})")
        log(f"{'='*60}")

        # Load harmonized data
        X, y, groups, dataset_ids = harmonize(target, strategy)

        target_results = {}

        for model_name in models:
            log(f"\n--- {model_name.upper()} ---")

            if model_name == 'lgbm':
                lgbm_params = tune_lgbm(X, y, n_trials=OPTUNA_TRIALS)
                train_fn = make_lgbm_train_fn(lgbm_params)
            elif model_name == 'xgboost':
                train_fn = make_xgboost_train_fn()
            elif model_name == 'catboost':
                train_fn = make_catboost_train_fn()
            elif model_name == 'rf':
                train_fn = make_rf_train_fn()
            elif model_name == 'logreg':
                train_fn = make_logreg_train_fn()
            else:
                raise ValueError(f"Unknown model: {model_name}")

            results = run_all_evaluations(
                X, y, groups, dataset_ids, train_fn,
                model_name=model_name, target=target,
                n_splits=n_splits,
            )

            target_results[model_name] = results

            # Save per-model results
            save_results(results, model_name, target, strategy)

        all_results[target] = target_results

    return all_results


def print_comparison_table(all_results: Dict):
    """Print a comparison table of all models across targets."""
    print(f"\n{'='*80}")
    print(f"  COMPARISON TABLE (LOSO Balanced Accuracy)")
    print(f"{'='*80}")

    models = set()
    for target_results in all_results.values():
        models |= set(target_results.keys())
    models = sorted(models)

    header = f"{'Model':15s}"
    for target in all_results.keys():
        header += f" | {target:>12s}"
    print(header)
    print('-' * len(header))

    for model in models:
        row = f"{model:15s}"
        for target, target_results in all_results.items():
            if model in target_results:
                m = target_results[model]['loso']['overall']
                bac = m.get('balanced_accuracy_mean', float('nan'))
                row += f" | {bac:>12.4f}"
            else:
                row += f" | {'N/A':>12s}"
        print(row)


if __name__ == '__main__':
    # Quick run with GroupKFold(10) for faster iteration
    results = run_baselines(
        targets=['stress'],
        strategy='shared',
        models=['logreg', 'rf', 'lgbm'],
        n_splits=10,
    )
    print_comparison_table(results)
