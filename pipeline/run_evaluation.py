"""
Comprehensive evaluation script for the enhanced pipeline.

Runs all comparisons:
1. StudentLife-only with all new features (population + personalized)
2. Combined (shared features) — population + personalized
3. Combined (extended features) — population + personalized
4. Cross-dataset transfer
5. Feature importance analysis

Constraints: no wearable data, no self-report history (ESM#LIK).
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score

from .harmonize import harmonize, _load_studentlife, _filter_disallowed_features
from .evaluate import eval_loso, eval_cross_dataset, eval_temporal_split, eval_loso_per_dataset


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


def tune_catboost(X, y, groups, n_trials=30):
    """Optuna-tune CatBoost with GroupKFold inner CV."""
    X_arr = X.values.astype(np.float32) if isinstance(X, pd.DataFrame) else X.astype(np.float32)

    def objective(trial):
        params = {
            'iterations': trial.suggest_int('iterations', 100, 500),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'depth': trial.suggest_int('depth', 3, 8),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 0.1, 10.0, log=True),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
            'auto_class_weights': 'Balanced',
            'random_seed': 42, 'verbose': 0,
        }
        gkf = GroupKFold(n_splits=5)
        scores = []
        for ti, vi in gkf.split(X_arr, y, groups):
            m = CatBoostClassifier(**params)
            m.fit(X_arr[ti], y[ti])
            scores.append(balanced_accuracy_score(y[vi], m.predict(X_arr[vi])))
        return np.mean(scores)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, study.best_value


def run_full_evaluation():
    """Run comprehensive evaluation across all configurations."""

    cb_fn = make_train_fn(CatBoostClassifier, iterations=300, learning_rate=0.05,
                          depth=6, l2_leaf_reg=1.0, auto_class_weights='Balanced',
                          random_seed=42, verbose=0)
    lgbm_fn = make_train_fn(LGBMClassifier, n_estimators=300, learning_rate=0.05,
                            max_depth=6, num_leaves=31, class_weight='balanced',
                            random_state=42, verbose=-1, n_jobs=-1)

    results = {}

    for target in ['stress', 'valence', 'arousal']:
        print('\n' + '=' * 80)
        print(f'  {target.upper()}')
        print('=' * 80)

        # Load data
        X_shared, y, groups, ds = harmonize(target, 'shared')
        X_ext, y_ext, groups_ext, ds_ext = harmonize(target, 'extended')

        k_mask = ds == 0
        s_mask = ds == 1

        # ─── StudentLife only (all features) ───
        X_s_raw, y_s, groups_s = _load_studentlife(target)
        X_s_raw = _filter_disallowed_features(X_s_raw)
        log(f"StudentLife-only: {X_s_raw.shape[1]} features")

        # 10-fold GroupKFold
        agg_s, _ = eval_loso(X_s_raw, y_s, groups_s, cb_fn, n_splits=10)
        log(f"  SL CatBoost 10-fold:  BAcc={agg_s['balanced_accuracy_mean']:.4f} ± {agg_s['balanced_accuracy_std']:.4f}")

        agg_s_lgbm, _ = eval_loso(X_s_raw, y_s, groups_s, lgbm_fn, n_splits=10)
        log(f"  SL LightGBM 10-fold:  BAcc={agg_s_lgbm['balanced_accuracy_mean']:.4f} ± {agg_s_lgbm['balanced_accuracy_std']:.4f}")

        # Personalized (temporal split)
        agg_s_temp, _ = eval_temporal_split(X_s_raw, y_s, groups_s, cb_fn)
        log(f"  SL Personalized:      BAcc={agg_s_temp['balanced_accuracy_mean']:.4f} ± {agg_s_temp['balanced_accuracy_std']:.4f}")

        # ─── Combined shared ───
        log(f"Combined shared: {X_shared.shape[1]} features")
        agg_cs, folds_cs = eval_loso(X_shared, y, groups, cb_fn, n_splits=10, dataset_ids=ds)
        log(f"  Shared CatBoost 10f:  BAcc={agg_cs['balanced_accuracy_mean']:.4f} ± {agg_cs['balanced_accuracy_std']:.4f}")

        # Combined shared — personalized
        agg_cs_temp, _ = eval_temporal_split(X_shared, y, groups, cb_fn)
        log(f"  Shared Personalized:  BAcc={agg_cs_temp['balanced_accuracy_mean']:.4f} ± {agg_cs_temp['balanced_accuracy_std']:.4f}")

        # ─── Combined extended ───
        log(f"Combined extended: {X_ext.shape[1]} features")
        agg_ce, _ = eval_loso(X_ext, y_ext, groups_ext, cb_fn, n_splits=10, dataset_ids=ds_ext)
        log(f"  Extended CatBoost 10f: BAcc={agg_ce['balanced_accuracy_mean']:.4f} ± {agg_ce['balanced_accuracy_std']:.4f}")

        # Extended — personalized
        agg_ce_temp, _ = eval_temporal_split(X_ext, y_ext, groups_ext, cb_fn)
        log(f"  Extended Personalized: BAcc={agg_ce_temp['balanced_accuracy_mean']:.4f} ± {agg_ce_temp['balanced_accuracy_std']:.4f}")

        # ─── Optuna-tuned CatBoost on best config ───
        log("Optuna tuning CatBoost on StudentLife-only...")
        best_params, best_inner = tune_catboost(X_s_raw, y_s, groups_s, n_trials=30)
        log(f"  Best inner BAcc: {best_inner:.4f}")

        def tuned_cb(Xtr, ytr, Xte):
            m = CatBoostClassifier(**best_params, auto_class_weights='Balanced',
                                   random_seed=42, verbose=0)
            m.fit(Xtr, ytr)
            return m.predict(Xte), m.predict_proba(Xte)[:, 1]

        agg_tuned, _ = eval_loso(X_s_raw, y_s, groups_s, tuned_cb, n_splits=10)
        log(f"  Tuned SL 10-fold:     BAcc={agg_tuned['balanced_accuracy_mean']:.4f} ± {agg_tuned['balanced_accuracy_std']:.4f}")

        # Tuned — personalized
        agg_tuned_temp, _ = eval_temporal_split(X_s_raw, y_s, groups_s, tuned_cb)
        log(f"  Tuned SL Personal:    BAcc={agg_tuned_temp['balanced_accuracy_mean']:.4f} ± {agg_tuned_temp['balanced_accuracy_std']:.4f}")

        # ─── Cross-dataset ───
        cross = eval_cross_dataset(X_shared, y, groups, ds, cb_fn)
        k2s = cross.get('k_to_s', {})
        s2k = cross.get('s_to_k', {})
        log(f"  Cross K→S:            BAcc={k2s.get('balanced_accuracy', 0):.4f}")
        log(f"  Cross S→K:            BAcc={s2k.get('balanced_accuracy', 0):.4f}")

        # ─── Feature importance (StudentLife-only) ───
        m = CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6,
                               auto_class_weights='Balanced', random_seed=42, verbose=0)
        m.fit(X_s_raw.values, y_s)
        imp = m.get_feature_importance()
        feat_imp = sorted(zip(X_s_raw.columns, imp), key=lambda x: -x[1])
        log(f"  Top 15 features:")
        for name, score in feat_imp[:15]:
            log(f"    {score:6.2f}  {name}")

        results[target] = {
            'sl_10fold': agg_s,
            'sl_personal': agg_s_temp,
            'sl_tuned_10fold': agg_tuned,
            'sl_tuned_personal': agg_tuned_temp,
            'combined_shared_10fold': agg_cs,
            'combined_shared_personal': agg_cs_temp,
            'combined_ext_10fold': agg_ce,
            'combined_ext_personal': agg_ce_temp,
            'cross_k2s': k2s,
            'cross_s2k': s2k,
        }

    # ─── Summary table ───
    print('\n\n' + '=' * 90)
    print('FINAL SUMMARY TABLE')
    print('=' * 90)
    print(f"{'Configuration':<35s} | {'Stress':>10s} | {'Valence':>10s} | {'Arousal':>10s}")
    print('-' * 75)

    configs = [
        ('SL CatBoost 10-fold', 'sl_10fold'),
        ('SL Tuned CatBoost 10-fold', 'sl_tuned_10fold'),
        ('SL Personalized', 'sl_personal'),
        ('SL Tuned Personalized', 'sl_tuned_personal'),
        ('Combined Shared 10-fold', 'combined_shared_10fold'),
        ('Combined Shared Personal', 'combined_shared_personal'),
        ('Combined Extended 10-fold', 'combined_ext_10fold'),
        ('Combined Extended Personal', 'combined_ext_personal'),
    ]

    for name, key in configs:
        vals = []
        for target in ['stress', 'valence', 'arousal']:
            r = results[target].get(key, {})
            bac = r.get('balanced_accuracy_mean', 0)
            std = r.get('balanced_accuracy_std', 0)
            vals.append(f"{bac:.3f}±{std:.3f}")
        print(f"{name:<35s} | {vals[0]:>10s} | {vals[1]:>10s} | {vals[2]:>10s}")

    print('-' * 75)
    for direction, key in [('Cross K→S', 'cross_k2s'), ('Cross S→K', 'cross_s2k')]:
        vals = []
        for target in ['stress', 'valence', 'arousal']:
            r = results[target].get(key, {})
            bac = r.get('balanced_accuracy', 0)
            vals.append(f"{bac:.3f}")
        print(f"{direction:<35s} | {vals[0]:>10s} | {vals[1]:>10s} | {vals[2]:>10s}")


if __name__ == '__main__':
    run_full_evaluation()
