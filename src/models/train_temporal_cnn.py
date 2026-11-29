
from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
from torch import nn

from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    precision_recall_curve,
)

ROOT = Path("data/processed")
OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 80
PATIENCE = 12
BATCH_SIZE = 16

# CPU is used for consistent behavior on this small dataset.
DEVICE = torch.device("cpu")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)


class TemporalCNN(nn.Module):
    def __init__(self, channels=6):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(channels, 16, 9, padding=4),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 32, 3, padding=1),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        h = self.features(x)
        avg = h.mean(dim=-1)
        maximum = h.max(dim=-1).values
        pooled = torch.cat([avg, maximum], dim=1)
        return self.classifier(pooled).squeeze(1)


def normalize_sequences(X, train_indices):
    """
    Fit channel normalization only on outer training
    participants. Missing intervals remain zero.
    Last channel is the existing valid-sample fraction.
    """
    X = X.astype(np.float32).copy()

    mask = X[:, :, -1] > 0
    n_motion = X.shape[-1] - 1

    means = np.zeros(n_motion, dtype=np.float32)
    stds = np.ones(n_motion, dtype=np.float32)

    for channel in range(n_motion):
        train_values = X[train_indices, :, channel]
        train_mask = mask[train_indices]

        valid_values = train_values[train_mask]

        if len(valid_values) == 0:
            raise ValueError("No valid training observations")

        means[channel] = valid_values.mean()
        stds[channel] = max(valid_values.std(), 1e-6)

        X[:, :, channel] = np.clip(
            (X[:, :, channel] - means[channel])
            / stds[channel],
            -8,
            8,
        )

        X[:, :, channel][~mask] = 0.0

    if not np.isfinite(X).all():
        raise ValueError("Nonfinite normalized sequences")

    return X


def find_inner_split(y, groups, train_indices, seed):
    """
    Split outer-training participants into training
    and validation participants, preserving group integrity.
    """
    candidates = GroupShuffleSplit(
        n_splits=50,
        test_size=0.25,
        random_state=seed,
    )

    subset_y = y[train_indices]
    subset_groups = groups[train_indices]

    for tr, val in candidates.split(
        train_indices, subset_y, subset_groups
    ):
        if (
            np.unique(subset_y[tr]).size == 2
            and np.unique(subset_y[val]).size == 2
        ):
            return train_indices[tr], train_indices[val]

    raise ValueError("Could not find two-class inner split")


def train_one_fold(X, y, train_idx, val_idx, fold):
    seed_everything(SEED + fold)

    model = TemporalCNN(X.shape[-1]).to(DEVICE)

    # The inner validation participants are not used
    # for fitting the class-weight ratio.
    positives = float(y[train_idx].sum())
    negatives = float(len(train_idx) - positives)

    pos_weight = torch.tensor(
        [negatives / max(positives, 1.0)],
        dtype=torch.float32,
        device=DEVICE,
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=0.001,
    )

    x_train = torch.tensor(
        X[train_idx].transpose(0, 2, 1),
        dtype=torch.float32,
    )
    y_train = torch.tensor(
        y[train_idx], dtype=torch.float32
    )

    x_val = torch.tensor(
        X[val_idx].transpose(0, 2, 1),
        dtype=torch.float32,
    )
    y_val = torch.tensor(
        y[val_idx], dtype=torch.float32
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()

        permutation = torch.randperm(len(train_idx))

        for start in range(
            0, len(train_idx), BATCH_SIZE
        ):
            batch = permutation[
                start:start + BATCH_SIZE
            ]

            optimizer.zero_grad()

            logits = model(x_train[batch])
            loss = criterion(logits, y_train[batch])

            loss.backward()
            optimizer.step()

        model.eval()

        with torch.no_grad():
            logits = model(x_val)
            val_loss = criterion(
                logits, y_val
            ).item()

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(
                model.state_dict()
            )
            stale = 0
        else:
            stale += 1

        if stale >= PATIENCE:
            break

    model.load_state_dict(best_state)
    model.eval()

    return model, best_epoch


def diagnostic_precision_90(y, scores):
    """
    Exploratory ranking diagnostic only.
    Threshold is chosen from held-out outcomes.
    """
    precision, recall, thresholds = (
        precision_recall_curve(y, scores)
    )

    eligible = [
        i for i in range(len(thresholds))
        if recall[i] >= 0.90
    ]

    if not eligible:
        return np.nan

    return float(max(precision[i] for i in eligible))


def main():
    seed_everything(SEED)

    archive = np.load(
        ROOT / "questset_temporal_3min.npz"
    )
    X = archive["X"].astype(np.float32)

    meta = pd.read_csv(
        ROOT / "questset_temporal_3min_labeled_metadata.csv"
    )

    if X.shape != (120, 180, 6):
        raise ValueError(f"Unexpected shape: {X.shape}")

    if len(meta) != len(X):
        raise ValueError("Metadata / tensor mismatch")

    keys = ["participant_id", "session_number"]

    if meta.duplicated(keys).any():
        raise ValueError("Duplicate metadata keys")

    if meta["post_ssq_total"].isna().any():
        raise ValueError("Missing labels")

    # Confirm metadata order against the original
    # extraction metadata stored alongside the tensor.
    original = pd.read_csv(
        ROOT / "questset_temporal_3min_metadata.csv"
    )

    if not meta[keys].equals(original[keys]):
        raise ValueError(
            "Temporal tensor and labels may be misaligned"
        )

    y = (
        meta["post_ssq_total"] > 30
    ).astype(np.int64).to_numpy()

    groups = meta["participant_id"].to_numpy()

    folds = GroupKFold(n_splits=5)

    oof = np.full(len(y), np.nan)
    fold_info = []

    print("=== TEMPORAL CNN EXPERIMENT ===")
    print("Input shape:", X.shape)
    print("Participants:", len(np.unique(groups)))
    print("High-risk sessions:", int(y.sum()))
    print("Device:", DEVICE)

    for fold, (outer_train, outer_test) in enumerate(
        folds.split(X, y, groups), 1
    ):
        inner_train, inner_val = find_inner_split(
            y, groups, outer_train, SEED + fold
        )

        # Fit scaling on inner-training participants
        # only, excluding validation and test groups.
        X_scaled = normalize_sequences(
            X, inner_train
        )

        train_groups = set(groups[inner_train])
        val_groups = set(groups[inner_val])
        test_groups = set(groups[outer_test])

        if (
            train_groups & val_groups
            or train_groups & test_groups
            or val_groups & test_groups
        ):
            raise ValueError("Participant leakage detected")

        model, best_epoch = train_one_fold(
            X_scaled, y,
            inner_train, inner_val, fold
        )

        x_test = torch.tensor(
            X_scaled[outer_test].transpose(0, 2, 1),
            dtype=torch.float32,
        )

        with torch.no_grad():
            logits = model(x_test)
            probabilities = torch.sigmoid(
                logits
            ).numpy()

        oof[outer_test] = probabilities

        fold_info.append({
            "fold": fold,
            "train_sessions": len(inner_train),
            "validation_sessions": len(inner_val),
            "test_sessions": len(outer_test),
            "test_positives": int(y[outer_test].sum()),
            "best_epoch": best_epoch,
        })

        print(
            f"Fold {fold}: "
            f"train={len(inner_train)} "
            f"val={len(inner_val)} "
            f"test={len(outer_test)} "
            f"positive_test={y[outer_test].sum()} "
            f"best_epoch={best_epoch}"
        )

    if not np.isfinite(oof).all():
        raise ValueError("Incomplete OOF predictions")

    n = int(np.ceil(0.20 * len(y)))
    top20 = np.zeros(len(y), dtype=int)
    top20[np.argsort(-oof)[:n]] = 1

    print("\n=== CNN RESULTS ===")
    print("ROC-AUC:", round(roc_auc_score(y, oof), 4))
    print(
        "PR-AUC:",
        round(average_precision_score(y, oof), 4)
    )
    print(
        "Brier:",
        round(brier_score_loss(y, oof), 4)
    )
    print(
        "Precision top 20%:",
        round(precision_score(y, top20), 4)
    )
    print(
        "Recall top 20%:",
        round(recall_score(y, top20), 4)
    )
    print(
        "Diagnostic precision at >=90% recall:",
        round(diagnostic_precision_90(y, oof), 4)
    )

    output = meta[keys].copy()
    output["actual"] = y
    output["cnn_probability"] = oof

    output.to_csv(
        OUT / "questset_temporal_cnn_oof.csv",
        index=False
    )

    pd.DataFrame(fold_info).to_csv(
        OUT / "questset_temporal_cnn_fold_info.csv",
        index=False
    )

    print("\nSaved OOF predictions and fold information.")
    print(
        "CNN output probabilities are not "
        "independently calibrated."
    )


if __name__ == "__main__":
    main()
