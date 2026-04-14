"""
Multi-task deep learning models for the combined emotional sensing pipeline.

Shared encoder (GRU or Transformer) with separate classification heads
for stress, valence, and arousal. Also supports single-task mode.

Architecture:
    Input: (batch, 8, D_seq) + (batch, D_static)
      ↓
    Shared Encoder → (batch, hidden_dim)
      ↓
    ┌─ Stress Head → sigmoid
    ├─ Valence Head → sigmoid
    └─ Arousal Head → sigmoid
"""

import copy
import os
import time
import warnings
from typing import Callable, Dict, List, Optional, Tuple

import cloudpickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import (
    GroupKFold,
    LeaveOneGroupOut,
    StratifiedShuffleSplit,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    PIPELINE_OUTPUT,
    TARGETS,
    RANDOM_STATE,
    DL_CONFIG,
    LOSO_N_SPLITS,
    WINDOW_DATA,
)
from .evaluate import (
    compute_metrics,
    aggregate_fold_metrics,
    print_metrics,
    save_results,
)
from .harmonize import harmonize

warnings.filterwarnings('ignore')

WINDOWS = list(WINDOW_DATA.keys())

# ─── Device ──────────────────────────────────────────────────────────
if torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
elif torch.cuda.is_available():
    DEVICE = torch.device('cuda')
else:
    DEVICE = torch.device('cpu')


def log(msg):
    from datetime import datetime as dt
    print(f'[{dt.now().strftime("%H:%M:%S")}] {msg}', flush=True)


def set_seed(seed=RANDOM_STATE):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ═══════════════════════════════════════════════════════════════════════
# Feature reshaping (reused from sequence_models.py)
# ═══════════════════════════════════════════════════════════════════════

def reshape_to_sequence(X: pd.DataFrame):
    """
    Parse column names to separate windowed vs static features.

    Windowed columns: '{SENSOR}#{STAT}#{WINDOW}' e.g. 'ACC_AXX#AVG#S30'
    Static columns: everything else

    Returns:
        X_seq: (N, 8, D_seq), X_static: (N, D_static)
    """
    cols = X.columns.tolist()
    window_set = set(WINDOWS)
    windowed = {}
    static_cols = []

    for col in cols:
        parts = col.rsplit('#', 1)
        if len(parts) == 2 and parts[1] in window_set:
            base_name = parts[0]
            window = parts[1]
            if window not in windowed:
                windowed[window] = {}
            windowed[window][base_name] = col
        else:
            static_cols.append(col)

    all_bases = [set(windowed.get(w, {}).keys()) for w in WINDOWS]
    all_union_bases = set.union(*all_bases) if all_bases else set()
    seq_feature_names = sorted(all_union_bases)
    D_seq = len(seq_feature_names)

    N = len(X)
    X_seq = np.zeros((N, len(WINDOWS), D_seq), dtype=np.float32)
    base_to_idx = {name: i for i, name in enumerate(seq_feature_names)}

    for w_idx, window in enumerate(WINDOWS):
        w_features = windowed.get(window, {})
        for base_name, col_name in w_features.items():
            d_idx = base_to_idx[base_name]
            vals = X[col_name].values
            if vals.dtype == bool:
                vals = vals.astype(np.float32)
            X_seq[:, w_idx, d_idx] = vals.astype(np.float32)

    X_static = np.zeros((N, len(static_cols)), dtype=np.float32)
    for i, col in enumerate(static_cols):
        vals = X[col].values
        if vals.dtype == bool:
            vals = vals.astype(np.float32)
        X_static[:, i] = vals.astype(np.float32)

    return X_seq, X_static, seq_feature_names, static_cols


def normalize_3d(X_seq_train, X_seq_test, X_static_train, X_static_test):
    """Normalize features per fold."""
    N_tr, W, D = X_seq_train.shape
    N_te = X_seq_test.shape[0]

    scaler_seq = StandardScaler()
    X_seq_train_flat = X_seq_train.reshape(N_tr * W, D)
    scaler_seq.fit(X_seq_train_flat)
    X_seq_train = scaler_seq.transform(X_seq_train_flat).reshape(N_tr, W, D).astype(np.float32)
    X_seq_test = scaler_seq.transform(
        X_seq_test.reshape(N_te * W, D)
    ).reshape(N_te, W, D).astype(np.float32)

    scaler_static = StandardScaler()
    scaler_static.fit(X_static_train)
    X_static_train = scaler_static.transform(X_static_train).astype(np.float32)
    X_static_test = scaler_static.transform(X_static_test).astype(np.float32)

    return X_seq_train, X_seq_test, X_static_train, X_static_test


# ═══════════════════════════════════════════════════════════════════════
# Model Architectures
# ═══════════════════════════════════════════════════════════════════════

class GRUEncoder(nn.Module):
    """Shared GRU encoder."""
    def __init__(self, d_seq, hidden=64):
        super().__init__()
        self.gru = nn.GRU(
            input_size=d_seq, hidden_size=hidden,
            num_layers=1, batch_first=True
        )
        self.out_dim = hidden

    def forward(self, x_seq):
        _, h_n = self.gru(x_seq)
        return h_n.squeeze(0)


class TransformerEncoder(nn.Module):
    """Shared Transformer encoder."""
    def __init__(self, d_seq, d_model=64, nhead=4, dim_ff=128, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(d_seq, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, 8, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.out_dim = d_model

    def forward(self, x_seq):
        x = self.proj(x_seq) + self.pos_enc
        x = self.transformer(x)
        return x.mean(dim=1)


class ClassificationHead(nn.Module):
    """Single binary classification head."""
    def __init__(self, in_dim, hidden=32, dropout=0.3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.fc(x)


class MultiTaskModel(nn.Module):
    """
    Multi-task model: shared encoder + task-specific heads.

    Supports both single-task and multi-task training via task_names parameter.
    """
    def __init__(self, d_seq, d_static, encoder_type='gru',
                 hidden=64, static_hidden=32, dropout=0.3,
                 task_names=None):
        super().__init__()

        if task_names is None:
            task_names = TARGETS

        # Shared encoder
        if encoder_type == 'gru':
            self.encoder = GRUEncoder(d_seq, hidden)
        elif encoder_type == 'transformer':
            self.encoder = TransformerEncoder(d_seq, d_model=hidden)
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        encoder_dim = self.encoder.out_dim

        # Static feature projection
        self.static_fc = nn.Sequential(
            nn.Linear(d_static, static_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        combined_dim = encoder_dim + static_hidden

        # Task-specific heads
        self.heads = nn.ModuleDict({
            name: ClassificationHead(combined_dim, hidden=32, dropout=dropout)
            for name in task_names
        })

        self.task_names = task_names

    def forward(self, x_seq, x_static, tasks=None):
        """
        Args:
            tasks: list of task names to compute. None = all tasks.

        Returns:
            dict of {task_name: logits (batch, 1)}
        """
        if tasks is None:
            tasks = self.task_names

        seq_out = self.encoder(x_seq)
        static_out = self.static_fc(x_static)
        combined = torch.cat([seq_out, static_out], dim=1)

        return {name: self.heads[name](combined) for name in tasks}


# ═══════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════

def train_single_task(
    model: nn.Module,
    X_seq_train, X_static_train, y_train,
    X_seq_test, X_static_test, y_test,
    task_name: str,
    config: dict = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Train model for a single task. Returns (y_pred, y_prob, epochs)."""
    if config is None:
        config = DL_CONFIG

    model = model.to(DEVICE)

    n_train = len(y_train)
    if n_train < 20:
        train_idx = np.arange(n_train)
        val_idx = np.array([], dtype=int)
        use_val = False
    else:
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=config['val_split'],
            random_state=RANDOM_STATE
        )
        train_idx, val_idx = next(sss.split(X_seq_train, y_train))
        use_val = True

    def to_tensors(seq, static, y):
        return (
            torch.tensor(seq, dtype=torch.float32),
            torch.tensor(static, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32).unsqueeze(1),
        )

    t_seq, t_static, t_y = to_tensors(
        X_seq_train[train_idx], X_static_train[train_idx], y_train[train_idx]
    )
    train_ds = TensorDataset(t_seq, t_static, t_y)
    train_loader = DataLoader(
        train_ds, batch_size=config['batch_size'], shuffle=True
    )

    if use_val:
        v_seq, v_static, v_y = to_tensors(
            X_seq_train[val_idx], X_static_train[val_idx], y_train[val_idx]
        )

    # Class-weighted loss
    n_pos = y_train[train_idx].sum()
    n_neg = len(y_train[train_idx]) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config['lr'], weight_decay=config['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=7, factor=0.5
    )

    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    max_epochs = config['max_epochs'] if use_val else min(50, config['max_epochs'])

    for epoch in range(max_epochs):
        model.train()
        for batch_seq, batch_static, batch_y in train_loader:
            batch_seq = batch_seq.to(DEVICE)
            batch_static = batch_static.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(batch_seq, batch_static, tasks=[task_name])
            loss = criterion(outputs[task_name], batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
            optimizer.step()

        if use_val:
            model.eval()
            with torch.no_grad():
                val_out = model(v_seq.to(DEVICE), v_static.to(DEVICE), tasks=[task_name])
                val_loss = criterion(val_out[task_name], v_y.to(DEVICE)).item()

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= config['patience']:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Predict
    model.eval()
    with torch.no_grad():
        test_seq = torch.tensor(X_seq_test, dtype=torch.float32).to(DEVICE)
        test_static = torch.tensor(X_static_test, dtype=torch.float32).to(DEVICE)
        logits = model(test_seq, test_static, tasks=[task_name])[task_name]
        y_prob = torch.sigmoid(logits).cpu().numpy().squeeze()
        y_pred = (y_prob >= 0.5).astype(int)

    return y_pred, y_prob, epoch + 1


# ═══════════════════════════════════════════════════════════════════════
# LOSO evaluation for deep learning
# ═══════════════════════════════════════════════════════════════════════

def eval_dl_loso(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    dataset_ids: np.ndarray,
    target: str,
    encoder_type: str = 'gru',
    n_splits: Optional[int] = None,
    config: dict = None,
) -> Tuple[Dict, List[Dict]]:
    """
    Run LOSO/GroupKFold CV for a deep learning model on a single target.
    """
    if config is None:
        config = DL_CONFIG
    set_seed()

    log(f"  Reshaping features for DL...")
    X_seq, X_static, seq_names, static_names = reshape_to_sequence(X)
    d_seq = X_seq.shape[2]
    d_static = X_static.shape[1]
    log(f"    X_seq: {X_seq.shape}, X_static: {X_static.shape}")

    if n_splits is None:
        splitter = LeaveOneGroupOut()
    else:
        splitter = GroupKFold(n_splits=n_splits)

    fold_metrics = []
    t0 = time.time()

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X_seq, y, groups)):
        X_seq_tr, X_seq_te = X_seq[train_idx], X_seq[test_idx]
        X_sta_tr, X_sta_te = X_static[train_idx], X_static[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Normalize
        X_seq_tr, X_seq_te, X_sta_tr, X_sta_te = normalize_3d(
            X_seq_tr, X_seq_te, X_sta_tr, X_sta_te
        )

        # Create fresh model per fold
        model = MultiTaskModel(
            d_seq, d_static,
            encoder_type=encoder_type,
            task_names=[target],
        )

        y_pred, y_prob, epochs = train_single_task(
            model, X_seq_tr, X_sta_tr, y_train,
            X_seq_te, X_sta_te, y_test,
            task_name=target, config=config,
        )

        m = compute_metrics(y_test, y_pred, y_prob)
        m['group'] = groups[test_idx[0]]
        m['epochs'] = epochs
        if dataset_ids is not None:
            m['dataset'] = int(dataset_ids[test_idx[0]])
        fold_metrics.append(m)

        if (fold_idx + 1) % 10 == 0:
            elapsed = time.time() - t0
            log(f"    Fold {fold_idx + 1}: BAcc={m['balanced_accuracy']:.3f}, "
                f"ep={epochs} ({elapsed:.0f}s)")

    elapsed = time.time() - t0
    agg = aggregate_fold_metrics(fold_metrics)
    log(f"    Done: {len(fold_metrics)} folds in {elapsed:.1f}s, "
        f"BAcc={agg.get('balanced_accuracy_mean', 0):.4f}")

    return agg, fold_metrics


# ═══════════════════════════════════════════════════════════════════════
# Cross-dataset evaluation for DL
# ═══════════════════════════════════════════════════════════════════════

def eval_dl_cross_dataset(
    X: pd.DataFrame,
    y: np.ndarray,
    dataset_ids: np.ndarray,
    target: str,
    encoder_type: str = 'gru',
    config: dict = None,
) -> Dict[str, Dict]:
    """Train on one dataset, test on the other."""
    if config is None:
        config = DL_CONFIG
    set_seed()

    X_seq, X_static, _, _ = reshape_to_sequence(X)
    d_seq, d_static = X_seq.shape[2], X_static.shape[1]
    results = {}

    for train_ds, test_ds, name in [
        (0, 1, 'k_to_s'),
        (1, 0, 's_to_k'),
    ]:
        train_mask = dataset_ids == train_ds
        test_mask = dataset_ids == test_ds

        X_seq_tr, X_seq_te = X_seq[train_mask], X_seq[test_mask]
        X_sta_tr, X_sta_te = X_static[train_mask], X_static[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]

        X_seq_tr, X_seq_te, X_sta_tr, X_sta_te = normalize_3d(
            X_seq_tr, X_seq_te, X_sta_tr, X_sta_te
        )

        model = MultiTaskModel(
            d_seq, d_static, encoder_type=encoder_type, task_names=[target]
        )

        y_pred, y_prob, epochs = train_single_task(
            model, X_seq_tr, X_sta_tr, y_train,
            X_seq_te, X_sta_te, y_test,
            task_name=target, config=config,
        )

        m = compute_metrics(y_test, y_pred, y_prob)
        results[name] = m
        direction = 'K→S' if name == 'k_to_s' else 'S→K'
        log(f"    {direction}: BAcc={m['balanced_accuracy']:.4f}, "
            f"MCC={m['mcc']:.4f}, ep={epochs}")

    return results


# ═══════════════════════════════════════════════════════════════════════
# Main runner
# ═══════════════════════════════════════════════════════════════════════

def run_dl_models(
    targets: list = None,
    strategy: str = 'shared',
    encoders: list = None,
    n_splits: int = None,
):
    """Run deep learning models across targets and evaluation strategies."""
    if targets is None:
        targets = TARGETS
    if encoders is None:
        encoders = ['gru', 'transformer']
    if n_splits is None:
        n_splits = LOSO_N_SPLITS

    all_results = {}

    for target in targets:
        log(f"\n{'='*60}")
        log(f"DL TARGET: {target} (strategy={strategy})")
        log(f"{'='*60}")

        X, y, groups, dataset_ids = harmonize(target, strategy)
        target_results = {}

        for enc_type in encoders:
            model_name = f'{enc_type}_single'
            log(f"\n--- {model_name.upper()} ---")

            # LOSO / GroupKFold
            loso_agg, loso_folds = eval_dl_loso(
                X, y, groups, dataset_ids, target,
                encoder_type=enc_type, n_splits=n_splits,
            )
            print_metrics(loso_agg, f'{model_name} / {target} / LOSO')

            # Cross-dataset
            cross_results = eval_dl_cross_dataset(
                X, y, dataset_ids, target,
                encoder_type=enc_type,
            )

            result = {
                'loso': {'overall': loso_agg, 'folds': loso_folds},
                'cross_dataset': cross_results,
            }
            target_results[model_name] = result
            save_results(result, model_name, target, strategy)

        all_results[target] = target_results

    return all_results


if __name__ == '__main__':
    # Quick test with GroupKFold(10)
    run_dl_models(
        targets=['stress'],
        strategy='shared',
        encoders=['gru'],
        n_splits=10,
    )
