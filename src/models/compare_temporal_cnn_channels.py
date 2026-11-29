
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
)

from train_temporal_cnn import (
    normalize_sequences,
    find_inner_split,
    train_one_fold,
    seed_everything,
)

ROOT = Path("data/processed")
OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

# Original channel indices:
# 0: head_speed_mean
# 1: head_speed_std
# 2: head_speed_p95
# 3: head_acceleration_mean
# 4: angular_speed_mean
# 5: valid_sample_fraction
#
# Always retain the validity channel as the last
# channel because normalize_sequences uses it
# to identify missing temporal intervals.

CONFIGURATIONS = {
    "speed_only": [0, 5],
    "acceleration_only": [3, 5],
    "angular_only": [4, 5],
    "all_channels": [0, 1, 2, 3, 4, 5],
}


def main():
    seed_everything(SEED)

    archive = np.load(
        ROOT / "questset_temporal_3min.npz"
    )
    X_full = archive["X"].astype(np.float32)

    meta = pd.read_csv(
        ROOT / "questset_temporal_3min_labeled_metadata.csv"
    )
    original = pd.read_csv(
        ROOT / "questset_temporal_3min_metadata.csv"
    )

    keys = ["participant_id", "session_number"]

    assert X_full.shape == (120, 180, 6)
    assert len(meta) == len(X_full)
    assert meta[keys].equals(original[keys])
    assert meta.post_ssq_total.notna().all()
    assert not meta.duplicated(keys).any()

    y = (
        meta.post_ssq_total > 30
    ).astype(int).to_numpy()

    groups = meta.participant_id.to_numpy()

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    folds = list(
        cv.split(X_full, y, groups)
    )

    print("=== TEMPORAL CNN CHANNEL ABLATION ===")
    print("Sessions:", len(y))
    print("Participants:", len(np.unique(groups)))
    print("High-risk:", int(y.sum()))

    for fold, (_, test) in enumerate(folds, 1):
        print(
            f"Fold {fold}: "
            f"sessions={len(test)} "
            f"positives={int(y[test].sum())}"
        )

    results = []
    predictions = []

    for name, channels in CONFIGURATIONS.items():
        print(f"\n=== {name.upper()} ===")

        X = X_full[:, :, channels]
        oof = np.full(len(y), np.nan)

        for fold, (outer_train, outer_test) in enumerate(
            folds, 1
        ):
            inner_train, inner_val = find_inner_split(
                y,
                groups,
                outer_train,
                SEED + fold,
            )

            # All three participant groups must be disjoint.
            train_groups = set(groups[inner_train])
            val_groups = set(groups[inner_val])
            test_groups = set(groups[outer_test])

            assert not train_groups & val_groups
            assert not train_groups & test_groups
            assert not val_groups & test_groups

            X_scaled = normalize_sequences(
                X, inner_train
            )

            model, best_epoch = train_one_fold(
                X_scaled,
                y,
                inner_train,
                inner_val,
                fold,
            )

            model.eval()
            x_test = torch.tensor(
                X_scaled[outer_test].transpose(0, 2, 1),
                dtype=torch.float32,
            )

            with torch.no_grad():
                probabilities = torch.sigmoid(
                    model(x_test)
                ).numpy()

            oof[outer_test] = probabilities

            print(
                f"Fold {fold}: "
                f"test={len(outer_test)} "
                f"positives={int(y[outer_test].sum())} "
                f"best_epoch={best_epoch}"
            )

        assert np.isfinite(oof).all()

        # Fixed screening capacity: top 20% of sessions.
        selected = np.zeros(len(y), dtype=int)
        n_select = int(np.ceil(0.20 * len(y)))
        selected[np.argsort(-oof)[:n_select]] = 1

        result = {
            "configuration": name,
            "roc_auc": roc_auc_score(y, oof),
            "pr_auc": average_precision_score(y, oof),
            "brier": brier_score_loss(y, oof),
            "precision_top20": precision_score(
                y, selected, zero_division=0
            ),
            "recall_top20": recall_score(
                y, selected, zero_division=0
            ),
        }

        results.append(result)

        for index in range(len(y)):
            predictions.append({
                "participant_id": meta.loc[
                    index, "participant_id"
                ],
                "session_number": meta.loc[
                    index, "session_number"
                ],
                "configuration": name,
                "actual": int(y[index]),
                "probability": float(oof[index]),
            })

        print(
            f"ROC={result['roc_auc']:.4f} "
            f"PR={result['pr_auc']:.4f} "
            f"Brier={result['brier']:.4f}"
        )

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUT / "questset_temporal_cnn_ablation.csv",
        index=False,
    )

    pd.DataFrame(predictions).to_csv(
        OUT / "questset_temporal_cnn_ablation_oof.csv",
        index=False,
    )

    print("\n=== FINAL COMPARISON ===")
    print(
        summary.sort_values(
            "pr_auc", ascending=False
        ).round(4).to_string(index=False)
    )

    print("\nResults saved.")
    print(
        "Exploratory model comparison only: "
        "no independent external test cohort."
    )


if __name__ == "__main__":
    main()
