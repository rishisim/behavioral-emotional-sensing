"""
Master script for the combined emotional sensing pipeline.

Runs the full pipeline: extract → harmonize → train → evaluate.

Usage:
    # Full pipeline with LOSO (slow, ~hours)
    python -m pipeline.run_all

    # Quick run with 10-fold GroupKFold (fast, ~minutes)
    python -m pipeline.run_all --quick

    # Just baselines
    python -m pipeline.run_all --baselines-only

    # Just deep learning
    python -m pipeline.run_all --dl-only
"""

import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np

from .config import PIPELINE_OUTPUT, TARGETS


def log(msg):
    print(f'[{datetime.now().strftime("%H:%M:%S")}] {msg}', flush=True)


def run_extraction():
    """Phase 1: Extract StudentLife features."""
    log("=" * 60)
    log("PHASE 1: StudentLife Feature Extraction")
    log("=" * 60)

    from .studentlife_extract import run_extraction as _run
    _run()


def run_harmonization(strategy='shared'):
    """Phase 2: Harmonize datasets."""
    log("=" * 60)
    log(f"PHASE 2: Harmonization (strategy={strategy})")
    log("=" * 60)

    from .harmonize import harmonize_all
    harmonize_all(strategy)


def run_baselines(targets=None, strategy='shared', n_splits=None):
    """Phase 3: Run baseline models."""
    log("=" * 60)
    log("PHASE 3: Baseline Models")
    log("=" * 60)

    from .baselines import run_baselines as _run, print_comparison_table
    results = _run(
        targets=targets,
        strategy=strategy,
        models=['logreg', 'rf', 'xgboost', 'catboost', 'lgbm'],
        n_splits=n_splits,
    )
    print_comparison_table(results)
    return results


def run_dl_models(targets=None, strategy='shared', n_splits=None):
    """Phase 4: Run deep learning models."""
    log("=" * 60)
    log("PHASE 4: Deep Learning Models")
    log("=" * 60)

    from .multitask_model import run_dl_models as _run
    results = _run(
        targets=targets,
        strategy=strategy,
        encoders=['gru', 'transformer'],
        n_splits=n_splits,
    )
    return results


def run_pretrained(targets=None, strategy='shared', n_splits=None):
    """Phase 5: Run pretrained + fine-tuned models."""
    log("=" * 60)
    log("PHASE 5: Pretrained + Fine-tuned Models")
    log("=" * 60)

    from .pretrain_combined import run_pretrained as _run
    results = _run(
        targets=targets,
        strategy=strategy,
        encoders=['gru', 'transformer'],
        n_splits=n_splits,
    )
    return results


def print_final_summary():
    """Print summary of all evaluation results."""
    import cloudpickle

    eval_dir = PIPELINE_OUTPUT / 'eval'
    if not eval_dir.exists():
        log("No evaluation results found.")
        return

    results = {}
    for f in sorted(eval_dir.iterdir()):
        if not f.name.endswith('.pkl'):
            continue
        parts = f.stem.split('_')
        # Format: {model}_{strategy}_{target}.pkl
        # But model names can have underscores (gru_single, gru_pretrained)
        # Parse from the end: target is last, strategy is second-to-last
        target = parts[-1]
        strategy = parts[-2]
        model = '_'.join(parts[:-2])

        with open(f, 'rb') as fh:
            data = cloudpickle.load(fh)

        if target not in results:
            results[target] = {}
        results[target][model] = data

    if not results:
        return

    log("\n" + "=" * 80)
    log("FINAL RESULTS SUMMARY")
    log("=" * 80)

    # Find all models and targets
    all_models = set()
    for target_data in results.values():
        all_models |= set(target_data.keys())
    all_models = sorted(all_models)
    all_targets = sorted(results.keys())

    # Print LOSO balanced accuracy table
    print(f"\n{'LOSO Balanced Accuracy':^80}")
    print("-" * 80)

    header = f"{'Model':25s}"
    for target in all_targets:
        header += f" | {target:>15s}"
    print(header)
    print("-" * len(header))

    for model in all_models:
        row = f"{model:25s}"
        for target in all_targets:
            if target in results and model in results[target]:
                data = results[target][model]
                loso = data.get('loso', {}).get('overall', {})
                bac = loso.get('balanced_accuracy_mean', float('nan'))
                std = loso.get('balanced_accuracy_std', float('nan'))
                row += f" | {bac:.4f}±{std:.4f}"
            else:
                row += f" | {'N/A':>15s}"
        print(row)

    # Print cross-dataset results
    print(f"\n{'Cross-Dataset Transfer (Balanced Accuracy)':^80}")
    print("-" * 80)

    for model in all_models:
        has_cross = False
        for target in all_targets:
            if target in results and model in results[target]:
                data = results[target][model]
                if 'cross_dataset' in data:
                    has_cross = True
                    break
        if not has_cross:
            continue

        print(f"\n  {model}:")
        for target in all_targets:
            if target not in results or model not in results[target]:
                continue
            data = results[target][model]
            cross = data.get('cross_dataset', {})
            if cross:
                k2s = cross.get('k_to_s', {})
                s2k = cross.get('s_to_k', {})
                print(f"    {target}: K→S={k2s.get('balanced_accuracy', 0):.4f}, "
                      f"S→K={s2k.get('balanced_accuracy', 0):.4f}")


def main():
    parser = argparse.ArgumentParser(description='Combined Emotional Sensing Pipeline')
    parser.add_argument('--quick', action='store_true',
                        help='Use 10-fold GroupKFold instead of LOSO')
    parser.add_argument('--baselines-only', action='store_true',
                        help='Only run baseline models')
    parser.add_argument('--dl-only', action='store_true',
                        help='Only run deep learning models')
    parser.add_argument('--pretrained-only', action='store_true',
                        help='Only run pretrained models')
    parser.add_argument('--targets', nargs='+', default=None,
                        choices=TARGETS, help='Targets to evaluate')
    parser.add_argument('--strategy', default='shared',
                        choices=['shared', 'extended'],
                        help='Feature strategy')
    parser.add_argument('--skip-extract', action='store_true',
                        help='Skip feature extraction (use existing pickles)')
    args = parser.parse_args()

    n_splits = 10 if args.quick else None
    targets = args.targets or TARGETS
    strategy = args.strategy

    t0 = time.time()

    # Phase 1: Extract
    if not args.skip_extract:
        run_extraction()

    # Phase 2: Harmonize
    run_harmonization(strategy)

    # Phase 3-5: Models
    if args.baselines_only:
        run_baselines(targets, strategy, n_splits)
    elif args.dl_only:
        run_dl_models(targets, strategy, n_splits)
    elif args.pretrained_only:
        run_pretrained(targets, strategy, n_splits)
    else:
        run_baselines(targets, strategy, n_splits)
        run_dl_models(targets, strategy, n_splits)
        run_pretrained(targets, strategy, n_splits)

    # Summary
    print_final_summary()

    elapsed = time.time() - t0
    log(f"\nTotal pipeline time: {elapsed / 60:.1f} minutes")


if __name__ == '__main__':
    main()
