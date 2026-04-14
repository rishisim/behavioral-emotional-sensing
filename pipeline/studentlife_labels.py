"""
StudentLife EMA label extraction and harmonization with K-EmoPhone.

Produces binary labels for stress, valence, and arousal from StudentLife EMA:
- Stress: from Stress EMA (5-point reversed scale, binarized at ≤ 2 = HIGH)
- Valence: from PAM picture_idx (4×4 grid, columns 3-4 = positive)
- Arousal: from PAM picture_idx (4×4 grid, rows 3-4 = high)
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    STUDENTLIFE_EMA,
    STUDENTLIFE_STRESS_THRESHOLD,
)


def _load_ema_responses(survey_name: str) -> Dict[str, List[dict]]:
    """Load all EMA responses for a given survey type, keyed by participant ID."""
    response_dir = STUDENTLIFE_EMA / 'response' / survey_name
    if not response_dir.exists():
        raise FileNotFoundError(f"EMA response directory not found: {response_dir}")

    responses = {}
    for f in sorted(response_dir.iterdir()):
        if not f.name.endswith('.json'):
            continue
        # Extract participant ID: e.g., "Stress_u00.json" → "u00"
        pid = f.stem.split('_', 1)[-1]
        with open(f) as fh:
            data = json.load(fh)
        responses[pid] = data

    return responses


def extract_stress_labels() -> pd.DataFrame:
    """
    Extract binary stress labels from StudentLife Stress EMA.

    Scale: [1] A little stressed, [2] Definitely stressed,
           [3] Stressed out, [4] Feeling good, [5] Feeling great
    Note: 1-3 are stressed states, 4-5 are non-stressed.

    Binarization: levels 1-2 → HIGH stress (1), levels 3-5 → LOW stress (0)
    Using threshold ≤ 2 to match K-EmoPhone's binarization at > 0.

    Returns DataFrame with columns: [pid, timestamp, stress_bin]
    """
    responses = _load_ema_responses('Stress')
    rows = []

    for pid, entries in responses.items():
        for entry in entries:
            # Skip entries without 'level' (null/incomplete responses)
            if 'level' not in entry:
                continue

            level = entry['level']
            if level is None or level == 'null':
                continue

            try:
                level = int(level)
            except (ValueError, TypeError):
                continue

            if level < 1 or level > 5:
                continue

            timestamp = datetime.fromtimestamp(entry['resp_time'], tz=timezone.utc)

            # Binarize: 1-2 = HIGH stress (1), 3-5 = LOW stress (0)
            stress_bin = 1 if level <= STUDENTLIFE_STRESS_THRESHOLD else 0

            rows.append({
                'pid': pid,
                'timestamp': timestamp,
                'stress_bin': stress_bin,
                'stress_raw': level,
            })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values(['pid', 'timestamp']).reset_index(drop=True)

    return df


def extract_pam_labels() -> pd.DataFrame:
    """
    Extract valence and arousal labels from PAM (Photographic Affect Meter).

    PAM uses a 4×4 grid of pictures mapping to Russell's circumplex:
    - 4 rows = arousal levels (row 1 = low, row 4 = high)
    - 4 columns = valence levels (col 1 = negative, col 4 = positive)

    picture_idx layout (1-16):
      Row 4 (high arousal): 13, 14, 15, 16
      Row 3:                 9, 10, 11, 12
      Row 2:                 5,  6,  7,  8
      Row 1 (low arousal):   1,  2,  3,  4
    Columns:           neg←  1   2   3   4  →pos

    Binarization:
    - Valence: columns 3-4 (idx % 4 ∈ {3, 0}) → POSITIVE (1), else NEGATIVE (0)
    - Arousal: rows 3-4 (idx > 8) → HIGH (1), else LOW (0)

    Returns DataFrame with columns: [pid, timestamp, valence_bin, arousal_bin]
    """
    responses = _load_ema_responses('PAM')
    rows = []

    for pid, entries in responses.items():
        for entry in entries:
            if 'picture_idx' not in entry:
                continue

            idx = entry['picture_idx']
            if idx is None:
                continue

            try:
                idx = int(idx)
            except (ValueError, TypeError):
                continue

            if idx < 1 or idx > 16:
                continue

            timestamp = datetime.fromtimestamp(entry['resp_time'], tz=timezone.utc)

            # Column: idx mod 4 (1-based): cols 3,4 = positive valence
            col = ((idx - 1) % 4) + 1  # 1-4
            valence_bin = 1 if col >= 3 else 0

            # Row: ceil(idx / 4): rows 3,4 = high arousal
            row = ((idx - 1) // 4) + 1  # 1-4
            arousal_bin = 1 if row >= 3 else 0

            rows.append({
                'pid': pid,
                'timestamp': timestamp,
                'valence_bin': valence_bin,
                'arousal_bin': arousal_bin,
                'pam_idx': idx,
                'pam_row': row,
                'pam_col': col,
            })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values(['pid', 'timestamp']).reset_index(drop=True)

    return df


def get_all_label_timestamps() -> Dict[str, pd.DataFrame]:
    """
    Get all label DataFrames keyed by target name.

    Returns:
        {
            'stress': DataFrame[pid, timestamp, stress_bin],
            'valence': DataFrame[pid, timestamp, valence_bin],
            'arousal': DataFrame[pid, timestamp, arousal_bin],
        }
    """
    stress_df = extract_stress_labels()
    pam_df = extract_pam_labels()

    result = {
        'stress': stress_df[['pid', 'timestamp', 'stress_bin']].copy(),
        'valence': pam_df[['pid', 'timestamp', 'valence_bin']].copy(),
        'arousal': pam_df[['pid', 'timestamp', 'arousal_bin']].copy(),
    }

    return result


def print_label_summary():
    """Print summary statistics for all labels."""
    labels = get_all_label_timestamps()

    for target, df in labels.items():
        col = f'{target}_bin'
        n_total = len(df)
        n_pids = df['pid'].nunique()
        n_pos = (df[col] == 1).sum()
        n_neg = (df[col] == 0).sum()
        per_pid = df.groupby('pid')[col].count()

        print(f"\n{'='*50}")
        print(f"  {target.upper()}")
        print(f"{'='*50}")
        print(f"  Total responses: {n_total}")
        print(f"  Participants:    {n_pids}")
        print(f"  HIGH (1):        {n_pos} ({100*n_pos/n_total:.1f}%)")
        print(f"  LOW (0):         {n_neg} ({100*n_neg/n_total:.1f}%)")
        print(f"  Per participant:  {per_pid.mean():.1f} ± {per_pid.std():.1f} "
              f"(min={per_pid.min()}, max={per_pid.max()})")


if __name__ == '__main__':
    print_label_summary()
