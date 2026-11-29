
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

DATA = Path(
    "data/processed/questset_second_generation_features.csv"
)

OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

BASELINE = [
    "3min_acceleration_3d_std",
    "3min_jerk_3d_std",
    "3min_jerk_3d_p95",
    "3min_direction_change_mean",
    "3min_direction_change_p95",
    "3min_angular_speed_change_mean",
    "3min_angular_speed_change_std",
    "3min_angular_speed_change_p95",
]

# Predefined temporal-rotation feature family.
# We are not selecting individual features by
# their observed Forklift AUC ranking.
ROTATION = [
    "3min_angular_velocity_mean_slope",
    "3min_angular_velocity_mean_temporal_std",
    "3min_angular_velocity_mean_temporal_range",
    "3min_angular_velocity_std_slope",
    "3min_angular_velocity_std_temporal_std",
    "3min_angular_velocity_std_temporal_range",
]

FEATURE_SETS = {
    "baseline": BASELINE,
    "temporal_rotation": ROTATION,
    "combined": BASELINE + ROTATION,
}


def build_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        )),
    ])


def main():
    data = pd.read_csv(DATA)

    data = data[
        data["window"] == "3min"
    ].copy()

    data = data.sort_values([
        "participant_id",
        "session_number",
    ]).reset_index(drop=True)

    assert len(data) == 120
    assert not data.duplicated([
        "participant_id",
        "session_number"
    ]).any()

    needed = set(
        f for fs in FEATURE_SETS.values() for f in fs
    )

    missing = needed - set(data.columns)
    if missing:
        raise ValueError(f"Missing features: {missing}")

    y = (
        data["post_ssq_total"] > 30
    ).astype(int).to_numpy()

    groups = data["participant_id"].to_numpy()

    folds = list(
        GroupKFold(n_splits=5).split(
            data, y, groups
        )
    )

    results = []
    predictions = []

    print("=== TEMPORAL ROTATION EXPERIMENT ===")
    print("Sessions:", len(data))
    print("Participants:", len(np.unique(groups)))
    print("High-risk:", int(y.sum()))

    for name, features in FEATURE_SETS.items():
        oof = np.full(len(data), np.nan)

        for fold, (train, test) in enumerate(folds, 1):
            assert not (
                set(groups[train]) & set(groups[test])
            )

            model = build_model()

            model.fit(
                data.iloc[train][features],
                y[train],
            )

            oof[test] = model.predict_proba(
                data.iloc[test][features]
            )[:, 1]

        assert np.isfinite(oof).all()

        result = {
            "model": name,
            "roc_auc": roc_auc_score(y, oof),
            "pr_auc": average_precision_score(y, oof),
            "brier": brier_score_loss(y, oof),
        }

        results.append(result)

        print(f"\n=== {name.upper()} ===")
        print(
            f"Overall ROC-AUC: {result['roc_auc']:.4f}"
        )
        print(
            f"Overall PR-AUC: {result['pr_auc']:.4f}"
        )
        print(
            f"Brier score: {result['brier']:.4f}"
        )

        for game in sorted(data.game_name.unique()):
            mask = (
                data.game_name.to_numpy() == game
            )

            game_y = y[mask]
            game_scores = oof[mask]

            if len(np.unique(game_y)) == 2:
                roc = roc_auc_score(
                    game_y, game_scores
                )
                pr = average_precision_score(
                    game_y, game_scores
                )

                print(
                    f"{game}: "
                    f"ROC={roc:.4f}, "
                    f"PR={pr:.4f}"
                )
            else:
                print(
                    f"{game}: ROC/PR undefined "
                    "(single-class outcomes)"
                )

        for i in range(len(data)):
            predictions.append({
                "participant_id": data.loc[
                    i, "participant_id"
                ],
                "session_number": data.loc[
                    i, "session_number"
                ],
                "game_name": data.loc[i, "game_name"],
                "model": name,
                "actual": int(y[i]),
                "probability": float(oof[i]),
            })

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUT / "questset_temporal_rotation_comparison.csv",
        index=False,
    )

    pd.DataFrame(predictions).to_csv(
        OUT / "questset_temporal_rotation_oof.csv",
        index=False,
    )

    print("\n=== FINAL COMPARISON ===")
    print(
        summary.round(4).to_string(index=False)
    )

    print("\nResults saved.")
    print(
        "Exploratory hypothesis test on an "
        "already-examined dataset."
    )


if __name__ == "__main__":
    main()
