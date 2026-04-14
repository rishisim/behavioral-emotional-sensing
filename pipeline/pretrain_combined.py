"""
Self-supervised pre-training for combined K-EmoPhone + StudentLife data.

Uses the same pretext tasks as the K-EmoPhone pretrain.py:
1. Masked Sensor Prediction — reconstruct randomly masked features
2. Temporal Order Prediction — predict if two windows are in correct order

Pre-trains encoders on ALL available labeled samples from both datasets
(we don't need unlabeled windows since we have plenty of labeled data).
"""

import copy
import os
import time
import warnings
from typing import Optional, Tuple

import cloudpickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler

from .config import (
    PIPELINE_OUTPUT,
    TARGETS,
    RANDOM_STATE,
    PRETRAIN_CONFIG,
    DL_CONFIG,
    WINDOW_DATA,
)
from .harmonize import harmonize
from .multitask_model import (
    reshape_to_sequence,
    normalize_3d,
    MultiTaskModel,
    train_single_task,
    DEVICE,
    log,
    set_seed,
)
from .evaluate import (
    compute_metrics,
    aggregate_fold_metrics,
    print_metrics,
    save_results,
)

warnings.filterwarnings('ignore')
WINDOWS = list(WINDOW_DATA.keys())


# ═══════════════════════════════════════════════════════════════════════
# Pretraining-compatible Encoder
# ═══════════════════════════════════════════════════════════════════════

class PretrainGRUEncoder(nn.Module):
    """GRU encoder that supports both pooled and per-window output."""
    def __init__(self, d_seq, d_static, hidden=64, static_hidden=32, dropout=0.3):
        super().__init__()
        self.d_seq = d_seq
        self.hidden = hidden
        self.static_hidden = static_hidden
        self.gru = nn.GRU(input_size=d_seq, hidden_size=hidden,
                          num_layers=1, batch_first=True)
        self.static_fc = nn.Sequential(
            nn.Linear(d_static, static_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.out_dim = hidden + static_hidden

    def forward(self, x_seq, x_static):
        _, h_n = self.gru(x_seq)
        seq_out = h_n.squeeze(0)
        static_out = self.static_fc(x_static)
        return torch.cat([seq_out, static_out], dim=1)

    def forward_per_window(self, x_seq, x_static):
        output, _ = self.gru(x_seq)  # (batch, 8, hidden)
        static_out = self.static_fc(x_static)
        return output, static_out


class PretrainTransformerEncoder(nn.Module):
    """Transformer encoder that supports both pooled and per-window output."""
    def __init__(self, d_seq, d_static, d_model=64, nhead=4,
                 dim_ff=128, static_hidden=32, dropout=0.3):
        super().__init__()
        self.d_seq = d_seq
        self.d_model = d_model
        self.static_hidden = static_hidden
        self.proj = nn.Linear(d_seq, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, 8, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.static_fc = nn.Sequential(
            nn.Linear(d_static, static_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.out_dim = d_model + static_hidden

    def forward(self, x_seq, x_static):
        x = self.proj(x_seq) + self.pos_enc
        x = self.transformer(x)
        seq_out = x.mean(dim=1)
        static_out = self.static_fc(x_static)
        return torch.cat([seq_out, static_out], dim=1)

    def forward_per_window(self, x_seq, x_static):
        x = self.proj(x_seq) + self.pos_enc
        x = self.transformer(x)  # (batch, 8, d_model)
        static_out = self.static_fc(x_static)
        return x, static_out


# ═══════════════════════════════════════════════════════════════════════
# Pretraining Heads
# ═══════════════════════════════════════════════════════════════════════

class MaskedSensorHead(nn.Module):
    """Reconstruct masked features from per-window encoder output."""
    def __init__(self, enc_hidden, d_seq):
        super().__init__()
        self.reconstruct = nn.Sequential(
            nn.Linear(enc_hidden, d_seq * 2),
            nn.ReLU(),
            nn.Linear(d_seq * 2, d_seq),
        )

    def forward(self, per_window_out):
        return self.reconstruct(per_window_out)


class TemporalOrderHead(nn.Module):
    """Predict if two representations are in correct temporal order."""
    def __init__(self, enc_dim):
        super().__init__()
        self.order_head = nn.Sequential(
            nn.Linear(enc_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, repr_a, repr_b):
        combined = torch.cat([repr_a, repr_b], dim=1)
        return self.order_head(combined)


# ═══════════════════════════════════════════════════════════════════════
# Pretraining Dataset
# ═══════════════════════════════════════════════════════════════════════

class PretrainDataset(Dataset):
    """Dataset for masked prediction + temporal order prediction."""
    def __init__(self, X_seq, X_static, groups, mask_ratio=0.2):
        self.X_seq = torch.tensor(X_seq, dtype=torch.float32)
        self.X_static = torch.tensor(X_static, dtype=torch.float32)
        self.groups = groups
        self.mask_ratio = mask_ratio

        self.pid_indices = {}
        for i, pid in enumerate(groups):
            if pid not in self.pid_indices:
                self.pid_indices[pid] = []
            self.pid_indices[pid].append(i)
        for pid in self.pid_indices:
            self.pid_indices[pid] = np.array(self.pid_indices[pid])

    def __len__(self):
        return len(self.X_seq)

    def __getitem__(self, idx):
        x_seq = self.X_seq[idx]
        x_static = self.X_static[idx]
        mask = (torch.rand_like(x_seq) < self.mask_ratio).float()

        pid = self.groups[idx]
        pid_idx = self.pid_indices[pid]
        other_idx = np.random.choice(pid_idx)
        x_seq_other = self.X_seq[other_idx]
        x_static_other = self.X_static[other_idx]
        correct_order = float(idx < other_idx)

        if np.random.random() < 0.5:
            return (x_seq, x_static, mask,
                    x_seq_other, x_static_other,
                    torch.tensor(correct_order, dtype=torch.float32))
        else:
            return (x_seq_other, x_static_other, mask,
                    x_seq, x_static,
                    torch.tensor(1.0 - correct_order, dtype=torch.float32))


# ═══════════════════════════════════════════════════════════════════════
# Pretraining Loop
# ═══════════════════════════════════════════════════════════════════════

def pretrain_encoder(
    X_seq: np.ndarray,
    X_static: np.ndarray,
    groups: np.ndarray,
    encoder_type: str = 'gru',
    config: dict = None,
) -> nn.Module:
    """
    Pre-train an encoder using masked prediction + temporal order prediction.

    Returns the pre-trained encoder module.
    """
    if config is None:
        config = PRETRAIN_CONFIG
    set_seed()

    d_seq = X_seq.shape[2]
    d_static = X_static.shape[1]

    # Normalize
    N, W, D = X_seq.shape
    scaler_seq = StandardScaler()
    X_seq_flat = X_seq.reshape(N * W, D)
    scaler_seq.fit(X_seq_flat)
    X_seq_norm = scaler_seq.transform(X_seq_flat).reshape(N, W, D).astype(np.float32)

    scaler_static = StandardScaler()
    X_static_norm = scaler_static.fit_transform(X_static).astype(np.float32)

    # Train/val split
    n_val = int(len(X_seq) * config['val_split'])
    indices = np.random.permutation(len(X_seq))
    train_idx, val_idx = indices[n_val:], indices[:n_val]

    train_ds = PretrainDataset(
        X_seq_norm[train_idx], X_static_norm[train_idx],
        groups[train_idx], config['mask_ratio']
    )
    train_loader = DataLoader(train_ds, batch_size=config['batch_size'],
                              shuffle=True, drop_last=True)

    val_ds = PretrainDataset(
        X_seq_norm[val_idx], X_static_norm[val_idx],
        groups[val_idx], config['mask_ratio']
    )
    val_loader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=False)

    # Build model
    if encoder_type == 'gru':
        encoder = PretrainGRUEncoder(d_seq, d_static).to(DEVICE)
        enc_window_hidden = encoder.hidden
    else:
        encoder = PretrainTransformerEncoder(d_seq, d_static).to(DEVICE)
        enc_window_hidden = encoder.d_model

    mask_head = MaskedSensorHead(enc_window_hidden, d_seq).to(DEVICE)
    temporal_head = TemporalOrderHead(encoder.out_dim).to(DEVICE)

    all_params = (list(encoder.parameters()) +
                  list(mask_head.parameters()) +
                  list(temporal_head.parameters()))

    optimizer = torch.optim.AdamW(all_params, lr=config['lr'],
                                  weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5
    )

    mask_criterion = nn.MSELoss()
    temporal_criterion = nn.BCEWithLogitsLoss()
    temporal_weight = config['temporal_weight']

    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0

    log(f"  Pre-training {encoder_type} encoder on {len(train_ds)} samples...")

    for epoch in range(config['max_epochs']):
        # ── Train ──
        encoder.train()
        mask_head.train()
        temporal_head.train()
        train_loss = 0.0

        for batch in train_loader:
            x_seq_a, x_static_a, mask, x_seq_b, x_static_b, order_label = batch
            x_seq_a, x_static_a = x_seq_a.to(DEVICE), x_static_a.to(DEVICE)
            mask = mask.to(DEVICE)
            x_seq_b, x_static_b = x_seq_b.to(DEVICE), x_static_b.to(DEVICE)
            order_label = order_label.to(DEVICE).unsqueeze(1)

            optimizer.zero_grad()

            # Masked prediction
            x_masked = x_seq_a * (1 - mask)
            per_window, _ = encoder.forward_per_window(x_masked, x_static_a)
            reconstruction = mask_head(per_window)
            mask_loss = mask_criterion(reconstruction * mask, x_seq_a * mask)

            # Temporal order prediction
            repr_a = encoder(x_seq_a, x_static_a)
            repr_b = encoder(x_seq_b, x_static_b)
            order_logits = temporal_head(repr_a, repr_b)
            temporal_loss = temporal_criterion(order_logits, order_label)

            loss = mask_loss + temporal_weight * temporal_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, config['grad_clip'])
            optimizer.step()
            train_loss += loss.item()

        # ── Validate ──
        encoder.eval()
        mask_head.eval()
        temporal_head.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                x_seq_a, x_static_a, mask, x_seq_b, x_static_b, order_label = batch
                x_seq_a, x_static_a = x_seq_a.to(DEVICE), x_static_a.to(DEVICE)
                mask = mask.to(DEVICE)
                x_seq_b, x_static_b = x_seq_b.to(DEVICE), x_static_b.to(DEVICE)
                order_label = order_label.to(DEVICE).unsqueeze(1)

                x_masked = x_seq_a * (1 - mask)
                per_window, _ = encoder.forward_per_window(x_masked, x_static_a)
                reconstruction = mask_head(per_window)
                mask_loss = mask_criterion(reconstruction * mask, x_seq_a * mask)

                repr_a = encoder(x_seq_a, x_static_a)
                repr_b = encoder(x_seq_b, x_static_b)
                order_logits = temporal_head(repr_a, repr_b)
                temporal_loss = temporal_criterion(order_logits, order_label)

                val_loss += (mask_loss + temporal_weight * temporal_loss).item()

        val_loss /= max(len(val_loader), 1)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(encoder.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config['patience']:
                log(f"    Early stopping at epoch {epoch + 1}")
                break

        if (epoch + 1) % 10 == 0:
            log(f"    Epoch {epoch + 1}: train_loss={train_loss/len(train_loader):.4f}, "
                f"val_loss={val_loss:.4f}")

    if best_state is not None:
        encoder.load_state_dict(best_state)

    log(f"    Pre-training done. Best val_loss={best_val_loss:.4f}")
    return encoder


# ═══════════════════════════════════════════════════════════════════════
# Fine-tuning with pre-trained encoder
# ═══════════════════════════════════════════════════════════════════════

class PretrainedClassifier(nn.Module):
    """Wraps a pretrained encoder with a classification head."""
    def __init__(self, encoder, task_names=None, head_hidden=32, dropout=0.3):
        super().__init__()
        self.encoder = encoder
        if task_names is None:
            task_names = TARGETS
        self.task_names = task_names

        enc_dim = encoder.out_dim
        self.heads = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(enc_dim, head_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(head_hidden, 1),
            )
            for name in task_names
        })

    def forward(self, x_seq, x_static, tasks=None):
        if tasks is None:
            tasks = self.task_names
        features = self.encoder(x_seq, x_static)
        return {name: self.heads[name](features) for name in tasks}


def finetune_pretrained(
    pretrained_encoder: nn.Module,
    X_seq_train, X_static_train, y_train,
    X_seq_test, X_static_test, y_test,
    task_name: str,
    config: dict = None,
    freeze_encoder_epochs: int = 5,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Fine-tune a pretrained encoder for classification.

    First trains only the head for `freeze_encoder_epochs`, then unfreezes.
    """
    if config is None:
        config = DL_CONFIG

    model = PretrainedClassifier(
        copy.deepcopy(pretrained_encoder), task_names=[task_name]
    ).to(DEVICE)

    # Phase 1: frozen encoder
    for param in model.encoder.parameters():
        param.requires_grad = False

    y_pred, y_prob, epochs = _train_classifier(
        model, X_seq_train, X_static_train, y_train,
        X_seq_test, X_static_test, y_test,
        task_name, config, max_epochs=freeze_encoder_epochs,
    )

    # Phase 2: unfreeze encoder
    for param in model.encoder.parameters():
        param.requires_grad = True

    y_pred, y_prob, epochs2 = _train_classifier(
        model, X_seq_train, X_static_train, y_train,
        X_seq_test, X_static_test, y_test,
        task_name, config,
    )

    return y_pred, y_prob, freeze_encoder_epochs + epochs2


def _train_classifier(
    model, X_seq_train, X_static_train, y_train,
    X_seq_test, X_static_test, y_test,
    task_name, config, max_epochs=None,
):
    """Inner training loop for a classifier model."""
    from sklearn.model_selection import StratifiedShuffleSplit

    if max_epochs is None:
        max_epochs = config['max_epochs']

    n_train = len(y_train)
    if n_train < 20:
        train_idx = np.arange(n_train)
        use_val = False
    else:
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=config['val_split'], random_state=RANDOM_STATE
        )
        train_idx, val_idx = next(sss.split(X_seq_train, y_train))
        use_val = True

    t_seq = torch.tensor(X_seq_train[train_idx], dtype=torch.float32)
    t_static = torch.tensor(X_static_train[train_idx], dtype=torch.float32)
    t_y = torch.tensor(y_train[train_idx], dtype=torch.float32).unsqueeze(1)

    from torch.utils.data import TensorDataset, DataLoader
    train_ds = TensorDataset(t_seq, t_static, t_y)
    train_loader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)

    if use_val:
        v_seq = torch.tensor(X_seq_train[val_idx], dtype=torch.float32)
        v_static = torch.tensor(X_static_train[val_idx], dtype=torch.float32)
        v_y = torch.tensor(y_train[val_idx], dtype=torch.float32).unsqueeze(1)

    n_pos = y_train[train_idx].sum()
    n_neg = len(y_train[train_idx]) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config['lr'],
                                  weight_decay=config['weight_decay'])

    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0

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

    model.eval()
    with torch.no_grad():
        test_seq = torch.tensor(X_seq_test, dtype=torch.float32).to(DEVICE)
        test_static = torch.tensor(X_static_test, dtype=torch.float32).to(DEVICE)
        logits = model(test_seq, test_static, tasks=[task_name])[task_name]
        y_prob = torch.sigmoid(logits).cpu().numpy().squeeze()
        y_pred = (y_prob >= 0.5).astype(int)

    return y_pred, y_prob, epoch + 1


# ═══════════════════════════════════════════════════════════════════════
# LOSO with pretraining + fine-tuning
# ═══════════════════════════════════════════════════════════════════════

def eval_pretrained_loso(
    X, y, groups, dataset_ids, target,
    encoder_type='gru', n_splits=None,
):
    """
    Run LOSO CV where the encoder is pretrained on train data, then fine-tuned.
    """
    from sklearn.model_selection import LeaveOneGroupOut, GroupKFold

    set_seed()
    X_seq, X_static, _, _ = reshape_to_sequence(X)
    d_seq, d_static = X_seq.shape[2], X_static.shape[1]

    if n_splits is None:
        splitter = LeaveOneGroupOut()
    else:
        splitter = GroupKFold(n_splits=n_splits)

    fold_metrics = []
    t0 = time.time()

    # Pre-train ONCE on all data (self-supervised, so no label leakage)
    log(f"  Pre-training encoder on full dataset...")
    pretrained_encoder = pretrain_encoder(X_seq, X_static, groups, encoder_type)

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X_seq, y, groups)):
        X_seq_tr, X_seq_te = X_seq[train_idx], X_seq[test_idx]
        X_sta_tr, X_sta_te = X_static[train_idx], X_static[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        X_seq_tr, X_seq_te, X_sta_tr, X_sta_te = normalize_3d(
            X_seq_tr, X_seq_te, X_sta_tr, X_sta_te
        )

        y_pred, y_prob, epochs = finetune_pretrained(
            pretrained_encoder,
            X_seq_tr, X_sta_tr, y_train,
            X_seq_te, X_sta_te, y_test,
            task_name=target,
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

    agg = aggregate_fold_metrics(fold_metrics)
    elapsed = time.time() - t0
    log(f"    Done: {len(fold_metrics)} folds in {elapsed:.1f}s, "
        f"BAcc={agg.get('balanced_accuracy_mean', 0):.4f}")

    return agg, fold_metrics


def run_pretrained(
    targets=None, strategy='shared', encoders=None, n_splits=None,
):
    """Run pretrained+finetuned models."""
    if targets is None:
        targets = TARGETS
    if encoders is None:
        encoders = ['gru', 'transformer']
    if n_splits is None:
        from .config import LOSO_N_SPLITS
        n_splits = LOSO_N_SPLITS

    all_results = {}
    for target in targets:
        log(f"\n{'='*60}")
        log(f"PRETRAINED TARGET: {target}")
        log(f"{'='*60}")

        X, y, groups, dataset_ids = harmonize(target, strategy)
        target_results = {}

        for enc_type in encoders:
            model_name = f'{enc_type}_pretrained'
            log(f"\n--- {model_name.upper()} ---")

            agg, folds = eval_pretrained_loso(
                X, y, groups, dataset_ids, target,
                encoder_type=enc_type, n_splits=n_splits,
            )
            print_metrics(agg, f'{model_name} / {target} / LOSO')

            result = {'loso': {'overall': agg, 'folds': folds}}
            target_results[model_name] = result
            save_results(result, model_name, target, strategy)

        all_results[target] = target_results

    return all_results


if __name__ == '__main__':
    run_pretrained(
        targets=['stress'],
        strategy='shared',
        encoders=['gru'],
        n_splits=10,
    )
