
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path("data/processed")
OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["participant_id", "session_number", "window"]
WINDOWS = ["1min", "3min", "5min"]

TRAFFIC = [
    "packet_rate_total",
    "bitrate_mbps_dl",
    "packet_size_std",
    "packet_rate_1s_std",
    "interarrival_std",
]

CONTEXT_NUMERIC = ["pre_ssq_total"]

CONTEXT_CATEGORICAL = [
    "vr_experience",
    "gaming_experience",
    "game_name",
    "game_speed",
]

ADVANCED_SUFFIXES = [
    "acceleration_3d_std",
    "jerk_3d_std",
    "jerk_3d_p95",
    "direction_change",
    "angular_speed_change",
]


def build_model(features, categorical):
    numeric = [c for c in features if c not in categorical]
    categories = [c for c in features if c in categorical]

    transformers = []

    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ))

    if categories:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="most_frequent"
                )),
                ("onehot", OneHotEncoder(
                    handle_unknown="ignore"
                )),
            ]),
            categories,
        ))

    return Pipeline([
        ("preprocess", ColumnTransformer(transformers)),
        ("classifier", LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        )),
    ])


def main():
    motion = pd.read_csv(
        ROOT / "questset_second_generation_features.csv"
    )
    traffic = pd.read_csv(
        ROOT / "questset_full_traffic_features.csv"
    )

    if motion.duplicated(KEYS).any():
        raise ValueError("Duplicate movement keys")

    if traffic.duplicated(KEYS).any():
        raise ValueError("Duplicate traffic keys")

    df = motion.merge(
        traffic[KEYS + TRAFFIC],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )

    if len(df) != 360:
        raise ValueError(
            f"Expected 360 matched rows, found {len(df)}"
        )

    results = []
    predictions = []
    reference_ids = None
    reference_folds = None

    for window in WINDOWS:
        data = df[df["window"] == window].copy()

        # Identical session ordering across all windows.
        data = data.sort_values(
            ["participant_id", "session_number"]
        ).reset_index(drop=True)

        if len(data) != 120:
            raise ValueError(
                f"Expected 120 rows for {window}"
            )

        current_ids = list(zip(
            data["participant_id"],
            data["session_number"],
        ))

        if reference_ids is None:
            reference_ids = current_ids
        elif current_ids != reference_ids:
            raise ValueError(
                "Session identifiers differ across windows"
            )

        acceleration = f"{window}_acceleration_3d_std"

        advanced = [
            col for col in data.columns
            if col.startswith(window + "_")
            and any(
                suffix in col
                for suffix in ADVANCED_SUFFIXES
            )
        ]

        advanced = sorted(set(advanced + [acceleration]))

        models = {
            "game_only": ["game_name"],
            "movement_only": [acceleration],
            "advanced_movement": advanced,
            "full_multimodal": (
                advanced
                + TRAFFIC
                + CONTEXT_NUMERIC
                + CONTEXT_CATEGORICAL
            ),
        }

        all_features = set(
            feature
            for features in models.values()
            for feature in features
        )

        missing = all_features - set(data.columns)
        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        # Verify actual feature availability before modeling.
        for feature in all_features:
            if data[feature].isna().all():
                raise ValueError(
                    f"{window}: feature entirely missing: "
                    f"{feature}"
                )

        y = (
            data["post_ssq_total"] > 30
        ).astype(int).to_numpy()

        groups = data["participant_id"].to_numpy()

        folds = list(
            GroupKFold(n_splits=5).split(
                data, y, groups
            )
        )

        if reference_folds is None:
            reference_folds = [
                test.tolist() for _, test in folds
            ]
        elif [
            test.tolist() for _, test in folds
        ] != reference_folds:
            raise ValueError(
                "Test folds differ across windows"
            )

        print(f"\n=== {window.upper()} ===")
        print("Sessions:", len(data))
        print("High-risk:", int(y.sum()))
        print("Advanced features:", advanced)

        for name, features in models.items():
            oof = np.full(len(data), np.nan)

            for train, test in folds:
                if len(np.unique(y[train])) < 2:
                    raise ValueError(
                        "Single-class training fold"
                    )

                model = build_model(
                    features,
                    CONTEXT_CATEGORICAL,
                )

                model.fit(
                    data.iloc[train][features],
                    y[train],
                )

                oof[test] = model.predict_proba(
                    data.iloc[test][features]
                )[:, 1]

            if not np.isfinite(oof).all():
                raise ValueError(
                    f"Invalid predictions: {window}/{name}"
                )

            # Fixed top-20% ranking evaluation.
            selected = np.zeros(len(y), dtype=int)
            n_select = int(np.ceil(0.20 * len(y)))

            selected[
                np.argsort(-oof)[:n_select]
            ] = 1

            row = {
                "window": window,
                "model": name,
                "n_features": len(features),
                "roc_auc": roc_auc_score(y, oof),
                "pr_auc": average_precision_score(
                    y, oof
                ),
                "brier": brier_score_loss(y, oof),
                "precision_top20": precision_score(
                    y, selected, zero_division=0
                ),
                "recall_top20": recall_score(
                    y, selected, zero_division=0
                ),
            }

            results.append(row)

            print(
                f"{name:20s} "
                f"ROC={row['roc_auc']:.4f} "
                f"PR={row['pr_auc']:.4f} "
                f"Brier={row['brier']:.4f} "
                f"P20={row['precision_top20']:.4f} "
                f"R20={row['recall_top20']:.4f}"
            )

            for i in range(len(data)):
                predictions.append({
                    "participant_id": data.loc[
                        i, "participant_id"
                    ],
                    "session_number": int(
                        data.loc[i, "session_number"]
                    ),
                    "window": window,
                    "model": name,
                    "actual": int(y[i]),
                    "probability": float(oof[i]),
                })

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUT / "questset_window_comparison.csv",
        index=False,
    )

    pd.DataFrame(predictions).to_csv(
        OUT / "questset_window_comparison_oof.csv",
        index=False,
    )

    print("\n=== FINAL COMPARISON ===")
    print(
        summary.round(4).to_string(index=False)
    )
    print("\nSaved results to results/tables/")


if __name__ == "__main__":
    main()
