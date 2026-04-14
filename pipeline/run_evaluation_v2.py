"""
Enhanced evaluation with key improvements:
1. Tree-based feature selection (fix overfitting on high-dimensional data)
2. Daily-level aggregation (reduce noise, improve sample-to-feature ratio)
3. Stacked ensemble (CatBoost + LightGBM + RF)
4. Personalized fine-tuning (global + per-user adaptation)

Constraints: no wearable data, no self-report history (ESM#LIK).
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from .harmonize import harmonize, _load_studentlife, _filter_disallowed_features
from .evaluate import (
    eval_loso, eval_cross_dataset, eval_temporal_split,
    compute_metrics, aggregate_fold_metrics,
)


def log(msg):
    from datetime import datetime as dt
    print(f'[{dt.now().strftime("%H:%M:%S")}] {msg}', flush=True)


def make_train_fn(model_cls, **kwargs):
    def fn(X_train, y_train, X_test):
        model = model_cls(**kwargs)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        return y_pred, y_prob
    return fn


# ═══════════════════════════════════════════════════════════════════════
# Improvement 1: Tree-Based Feature Selection (fast, per-fold)
# ═══════════════════════════════════════════════════════════════════════

def make_tree_selected_train_fn(model_cls, max_features=100, **model_kwargs):
    """
    Feature selection using LightGBM feature importance (fast, multi-threaded).
    Trains a quick LightGBM to rank features, selects top-K, then trains model.
    """
    def fn(X_train, y_train, X_test):
        # Quick LightGBM for feature ranking
        selector = LGBMClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            class_weight='balanced', random_state=42, verbose=-1, n_jobs=-1
        )
        selector.fit(X_train, y_train)
        importances = selector.feature_importances_
        top_idx = np.argsort(importances)[-max_features:]
        top_idx = np.sort(top_idx)

        model = model_cls(**model_kwargs)
        model.fit(X_train[:, top_idx], y_train)
        y_pred = model.predict(X_test[:, top_idx])
        y_prob = model.predict_proba(X_test[:, top_idx])[:, 1]
        return y_pred, y_prob
    return fn


# ═══════════════════════════════════════════════════════════════════════
# Improvement 2: Daily-Level Aggregation
# ═══════════════════════════════════════════════════════════════════════

def aggregate_to_daily(X, y, groups, emas_per_day=6):
    """
    Aggregate per-EMA samples to daily level.
    Features: mean per participant-day.
    Labels: majority vote per participant-day.
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    cols = X.columns.tolist() if isinstance(X, pd.DataFrame) else None

    daily_feats = []
    daily_ys = []
    daily_groups = []

    for gid in np.unique(groups):
        mask = groups == gid
        idx = np.where(mask)[0]
        if len(idx) < 3:
            continue

        # Split into daily chunks
        n_days = max(1, len(idx) // emas_per_day)
        for day_i in range(n_days):
            start = day_i * emas_per_day
            end = min(start + emas_per_day, len(idx))
            if end <= start:
                continue
            day_idx = idx[start:end]

            daily_feats.append(X_arr[day_idx].mean(axis=0))
            # Majority vote for label
            day_labels = y[day_idx]
            daily_ys.append(int(np.round(day_labels.mean())))
            daily_groups.append(gid)

    X_daily = pd.DataFrame(daily_feats, columns=cols)
    y_daily = np.array(daily_ys)
    groups_daily = np.array(daily_groups)

    return X_daily, y_daily, groups_daily


# ═══════════════════════════════════════════════════════════════════════
# Improvement 3: Stacked Ensemble
# ═══════════════════════════════════════════════════════════════════════

def make_stacked_train_fn():
    """CatBoost + LightGBM + RF → LogReg meta-learner."""
    def fn(X_train, y_train, X_test):
        base_configs = [
            CatBoostClassifier(
                iterations=300, learning_rate=0.05, depth=6,
                auto_class_weights='Balanced', random_seed=42, verbose=0),
            LGBMClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=6,
                class_weight='balanced', random_state=42, verbose=-1, n_jobs=-1),
            RandomForestClassifier(
                n_estimators=300, max_depth=10, class_weight='balanced',
                random_state=42, n_jobs=-1),
        ]

        n_base = len(base_configs)
        meta_train = np.zeros((len(y_train), n_base))
        meta_test = np.zeros((len(X_test), n_base))

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        for i, base_model in enumerate(base_configs):
            test_preds = []
            for tr_idx, val_idx in skf.split(X_train, y_train):
                m = type(base_model)(**base_model.get_params())
                m.fit(X_train[tr_idx], y_train[tr_idx])
                meta_train[val_idx, i] = m.predict_proba(X_train[val_idx])[:, 1]
                test_preds.append(m.predict_proba(X_test)[:, 1])

            meta_test[:, i] = np.mean(test_preds, axis=0)

        meta_lr = LogisticRegression(
            class_weight='balanced', random_state=42, max_iter=1000
        )
        meta_lr.fit(meta_train, y_train)
        y_prob = meta_lr.predict_proba(meta_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        return y_pred, y_prob
    return fn


# ═══════════════════════════════════════════════════════════════════════
# Improvement 4: Personalized Fine-Tuning
# ═══════════════════════════════════════════════════════════════════════

def eval_personalized_finetuned(X, y, groups, min_samples=10, train_ratio=0.7):
    """
    Global-to-local: train on all other participants, fine-tune on target's
    first 70%, blend predictions on last 30%.
    """
    import time
    unique_groups = np.unique(groups)
    fold_metrics = []
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    t0 = time.time()

    for gid in unique_groups:
        mask = groups == gid
        idx = np.where(mask)[0]
        if len(idx) < min_samples:
            continue

        split_point = int(len(idx) * train_ratio)
        if split_point < 5 or (len(idx) - split_point) < 3:
            continue

        p_train_idx = idx[:split_point]
        p_test_idx = idx[split_point:]

        if len(np.unique(y[p_train_idx])) < 2:
            continue

        other_idx = np.where(groups != gid)[0]

        scaler = StandardScaler()
        X_global = scaler.fit_transform(X_arr[other_idx])
        X_p_train = scaler.transform(X_arr[p_train_idx])
        X_p_test = scaler.transform(X_arr[p_test_idx])

        # Global model
        global_m = CatBoostClassifier(
            iterations=300, learning_rate=0.05, depth=6,
            auto_class_weights='Balanced', random_seed=42, verbose=0
        )
        global_m.fit(X_global, y[other_idx])
        global_prob = global_m.predict_proba(X_p_test)[:, 1]

        # Personalized model (regularized for small data)
        n_p = len(p_train_idx)
        personal_m = CatBoostClassifier(
            iterations=min(100, n_p * 5), learning_rate=0.1, depth=4,
            auto_class_weights='Balanced', random_seed=42, verbose=0,
            l2_leaf_reg=5.0,
        )
        personal_m.fit(X_p_train, y[p_train_idx])
        personal_prob = personal_m.predict_proba(X_p_test)[:, 1]

        # Blend
        pw = min(0.5, n_p / 100)
        blended_prob = (1 - pw) * global_prob + pw * personal_prob
        blended_pred = (blended_prob >= 0.5).astype(int)

        m = compute_metrics(y[p_test_idx], blended_pred, blended_prob)
        m['group'] = gid
        fold_metrics.append(m)

    elapsed = time.time() - t0
    agg = aggregate_fold_metrics(fold_metrics)
    log(f"    Personalized FT: {len(fold_metrics)} participants in {elapsed:.1f}s, "
        f"BAcc={agg.get('balanced_accuracy_mean', 0):.4f}")
    return agg, fold_metrics


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def run_v2_evaluation():
    cb_fn = make_train_fn(CatBoostClassifier, iterations=300, learning_rate=0.05,
                          depth=6, l2_leaf_reg=1.0, auto_class_weights='Balanced',
                          random_seed=42, verbose=0)

    results = {}

    for target in ['stress', 'valence', 'arousal']:
        print('\n' + '=' * 80)
        print(f'  {target.upper()} — ENHANCED EVALUATION')
        print('=' * 80)

        X_shared, y, groups, ds = harmonize(target, 'shared')
        X_ext, y_ext, groups_ext, ds_ext = harmonize(target, 'extended')
        X_s_raw, y_s, groups_s = _load_studentlife(target)
        X_s_raw = _filter_disallowed_features(X_s_raw)

        tr = {}

        # ─── Baseline ───
        log("Baseline: Combined Extended CatBoost 10-fold")
        agg, _ = eval_loso(X_ext, y_ext, groups_ext, cb_fn, n_splits=10, dataset_ids=ds_ext)
        log(f"  BAcc={agg['balanced_accuracy_mean']:.4f} ± {agg['balanced_accuracy_std']:.4f}")
        tr['baseline_ext'] = agg

        # ─── Tree-based feature selection ───
        log("\nIMPROVEMENT 1: Tree-Based Feature Selection")

        # SL-only
        for k in [50, 100, 200]:
            sel_fn = make_tree_selected_train_fn(
                CatBoostClassifier, max_features=k,
                iterations=300, learning_rate=0.05, depth=6,
                auto_class_weights='Balanced', random_seed=42, verbose=0
            )
            agg, _ = eval_loso(X_s_raw, y_s, groups_s, sel_fn, n_splits=10)
            log(f"  SL TreeSel-{k}:       BAcc={agg['balanced_accuracy_mean']:.4f} ± {agg['balanced_accuracy_std']:.4f}")
            tr[f'sl_tree_{k}'] = agg

        # Extended
        for k in [100, 200, 500]:
            sel_fn = make_tree_selected_train_fn(
                CatBoostClassifier, max_features=k,
                iterations=300, learning_rate=0.05, depth=6,
                auto_class_weights='Balanced', random_seed=42, verbose=0
            )
            agg, _ = eval_loso(X_ext, y_ext, groups_ext, sel_fn, n_splits=10, dataset_ids=ds_ext)
            log(f"  Ext TreeSel-{k}:      BAcc={agg['balanced_accuracy_mean']:.4f} ± {agg['balanced_accuracy_std']:.4f}")
            tr[f'ext_tree_{k}'] = agg

        # ─── Daily aggregation ───
        log("\nIMPROVEMENT 2: Daily-Level Aggregation")

        X_s_daily, y_s_daily, g_s_daily = aggregate_to_daily(X_s_raw, y_s, groups_s)
        log(f"  SL daily: {len(y_s_daily)} days from {len(y_s)} EMAs, bal={y_s_daily.mean():.3f}")
        agg, _ = eval_loso(X_s_daily, y_s_daily, g_s_daily, cb_fn, n_splits=10)
        log(f"  SL Daily CatBoost:   BAcc={agg['balanced_accuracy_mean']:.4f} ± {agg['balanced_accuracy_std']:.4f}")
        tr['sl_daily'] = agg

        # SL daily + feature selection
        sel_daily_fn = make_tree_selected_train_fn(
            CatBoostClassifier, max_features=100,
            iterations=300, learning_rate=0.05, depth=6,
            auto_class_weights='Balanced', random_seed=42, verbose=0
        )
        agg, _ = eval_loso(X_s_daily, y_s_daily, g_s_daily, sel_daily_fn, n_splits=10)
        log(f"  SL Daily TreeSel-100: BAcc={agg['balanced_accuracy_mean']:.4f} ± {agg['balanced_accuracy_std']:.4f}")
        tr['sl_daily_tree100'] = agg

        # Combined daily
        X_ext_daily, y_ext_daily, g_ext_daily = aggregate_to_daily(X_ext, y_ext, groups_ext)
        log(f"  Ext daily: {len(y_ext_daily)} days, bal={y_ext_daily.mean():.3f}")
        agg, _ = eval_loso(X_ext_daily, y_ext_daily, g_ext_daily, cb_fn, n_splits=10)
        log(f"  Ext Daily CatBoost:  BAcc={agg['balanced_accuracy_mean']:.4f} ± {agg['balanced_accuracy_std']:.4f}")
        tr['ext_daily'] = agg

        # Shared daily
        X_sh_daily, y_sh_daily, g_sh_daily = aggregate_to_daily(X_shared, y, groups)
        log(f"  Shared daily: {len(y_sh_daily)} days, bal={y_sh_daily.mean():.3f}")
        agg, _ = eval_loso(X_sh_daily, y_sh_daily, g_sh_daily, cb_fn, n_splits=10)
        log(f"  Shared Daily CatBoost: BAcc={agg['balanced_accuracy_mean']:.4f} ± {agg['balanced_accuracy_std']:.4f}")
        tr['shared_daily'] = agg

        # ─── Stacked ensemble ───
        log("\nIMPROVEMENT 3: Stacked Ensemble")

        stacked_fn = make_stacked_train_fn()
        agg, _ = eval_loso(X_shared, y, groups, stacked_fn, n_splits=10, dataset_ids=ds)
        log(f"  Shared Stacked:      BAcc={agg['balanced_accuracy_mean']:.4f} ± {agg['balanced_accuracy_std']:.4f}")
        tr['shared_stacked'] = agg

        # Stacked on extended with tree selection
        def stacked_tree_fn(X_train, y_train, X_test):
            # Tree-based selection
            selector = LGBMClassifier(
                n_estimators=100, max_depth=4, class_weight='balanced',
                random_state=42, verbose=-1, n_jobs=-1
            )
            selector.fit(X_train, y_train)
            top_idx = np.argsort(selector.feature_importances_)[-200:]
            top_idx = np.sort(top_idx)
            return make_stacked_train_fn()(X_train[:, top_idx], y_train, X_test[:, top_idx])

        agg, _ = eval_loso(X_ext, y_ext, groups_ext, stacked_tree_fn, n_splits=10, dataset_ids=ds_ext)
        log(f"  Ext TreeSel+Stacked: BAcc={agg['balanced_accuracy_mean']:.4f} ± {agg['balanced_accuracy_std']:.4f}")
        tr['ext_tree_stacked'] = agg

        # ─── Personalized fine-tuning ───
        log("\nIMPROVEMENT 4: Personalized Fine-Tuning")

        agg, _ = eval_personalized_finetuned(X_s_raw, y_s, groups_s)
        tr['sl_pft'] = agg

        agg, _ = eval_personalized_finetuned(X_shared, y, groups)
        tr['shared_pft'] = agg

        agg, _ = eval_personalized_finetuned(X_ext, y_ext, groups_ext)
        tr['ext_pft'] = agg

        results[target] = tr

    # ─── Summary ───
    print('\n\n' + '=' * 95)
    print('ENHANCED EVALUATION SUMMARY')
    print('=' * 95)
    print(f"{'Configuration':<40s} | {'Stress':>12s} | {'Valence':>12s} | {'Arousal':>12s}")
    print('-' * 85)

    configs = [
        ('Baseline Ext 10-fold', 'baseline_ext'),
        ('', ''),
        ('SL TreeSel-50', 'sl_tree_50'),
        ('SL TreeSel-100', 'sl_tree_100'),
        ('SL TreeSel-200', 'sl_tree_200'),
        ('Ext TreeSel-100', 'ext_tree_100'),
        ('Ext TreeSel-200', 'ext_tree_200'),
        ('Ext TreeSel-500', 'ext_tree_500'),
        ('', ''),
        ('SL Daily', 'sl_daily'),
        ('SL Daily TreeSel-100', 'sl_daily_tree100'),
        ('Ext Daily', 'ext_daily'),
        ('Shared Daily', 'shared_daily'),
        ('', ''),
        ('Shared Stacked', 'shared_stacked'),
        ('Ext TreeSel+Stacked', 'ext_tree_stacked'),
        ('', ''),
        ('SL Personalized FT', 'sl_pft'),
        ('Shared Personalized FT', 'shared_pft'),
        ('Ext Personalized FT', 'ext_pft'),
    ]

    for name, key in configs:
        if not name:
            print('-' * 85)
            continue
        vals = []
        for target in ['stress', 'valence', 'arousal']:
            r = results[target].get(key, {})
            bac = r.get('balanced_accuracy_mean', 0)
            std = r.get('balanced_accuracy_std', 0)
            vals.append(f"{bac:.3f}±{std:.3f}")
        print(f"{name:<40s} | {vals[0]:>12s} | {vals[1]:>12s} | {vals[2]:>12s}")

    return results


if __name__ == '__main__':
    run_v2_evaluation()
