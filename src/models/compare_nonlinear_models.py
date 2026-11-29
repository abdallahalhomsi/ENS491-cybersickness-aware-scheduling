
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import GroupKFold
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

WINDOW = "3min"
KEYS = ["participant_id", "session_number", "window"]

MOVEMENT = [
    "3min_acceleration_3d_std",
    "3min_jerk_3d_std",
    "3min_jerk_3d_p95",
    "3min_direction_change_mean",
    "3min_direction_change_p95",
    "3min_angular_speed_change_mean",
    "3min_angular_speed_change_std",
    "3min_angular_speed_change_p95",
]

TRAFFIC = [
    "packet_rate_total",
    "bitrate_mbps_dl",
    "packet_size_std",
    "packet_rate_1s_std",
    "interarrival_std",
]

USER = [
    "pre_ssq_total",
    "vr_experience",
    "gaming_experience",
]

GAME = ["game_name", "game_speed"]

CATEGORICAL = [
    "vr_experience",
    "gaming_experience",
    "game_name",
    "game_speed",
]

FEATURE_SETS = {
    "game_only": ["game_name"],
    "advanced_movement": MOVEMENT,
    "full_multimodal": MOVEMENT + TRAFFIC + USER + GAME,
}


def build_model(features, algorithm):
    numerical = [
        c for c in features if c not in CATEGORICAL
    ]
    categorical = [
        c for c in features if c in CATEGORICAL
    ]

    transformers = []

    if numerical:
        transformers.append((
            "numeric",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            numerical,
        ))

    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(
                    strategy="most_frequent"
                )),
                ("encode", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                )),
            ]),
            categorical,
        ))

    preprocess = ColumnTransformer(
        transformers,
        sparse_threshold=0,
    )

    if algorithm == "logistic":
        classifier = LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        )

    elif algorithm == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

    elif algorithm == "hist_gradient_boosting":
        classifier = HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=15,
            l2_regularization=10.0,
            early_stopping=False,
            random_state=42,
        )

    else:
        raise ValueError("Unknown algorithm")

    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", classifier),
    ])


def diagnostic_high_recall_precision(y, probabilities):
    """
    Diagnostic only: selects a threshold using the
    held-out outcomes. NOT a deployable estimate.
    """
    precision, recall, thresholds = precision_recall_curve(
        y, probabilities
    )

    valid = [
        i for i in range(len(thresholds))
        if recall[i] >= 0.90
    ]

    if not valid:
        return np.nan, np.nan

    best = max(valid, key=lambda i: precision[i])

    return float(precision[best]), float(recall[best])


def main():
    movement = pd.read_csv(
        ROOT / "questset_second_generation_features.csv"
    )
    traffic = pd.read_csv(
        ROOT / "questset_full_traffic_features.csv"
    )

    movement = movement[
        movement["window"] == WINDOW
    ].copy()

    traffic = traffic[
        traffic["window"] == WINDOW
    ].copy()

    if movement.duplicated(KEYS).any():
        raise ValueError("Duplicate movement keys")

    if traffic.duplicated(KEYS).any():
        raise ValueError("Duplicate traffic keys")

    data = movement.merge(
        traffic[KEYS + TRAFFIC],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )

    data = data.sort_values([
        "participant_id",
        "session_number",
    ]).reset_index(drop=True)

    if len(data) != 120:
        raise ValueError("Expected 120 matched sessions")

    needed = set(
        f for fs in FEATURE_SETS.values() for f in fs
    )

    missing = needed - set(data.columns)
    if missing:
        raise ValueError(f"Missing features: {missing}")

    if data["post_ssq_total"].isna().any():
        raise ValueError("Missing target values")

    y = (
        data["post_ssq_total"] > 30
    ).astype(int).to_numpy()

    groups = data["participant_id"].to_numpy()

    folds = list(
        GroupKFold(n_splits=5).split(
            data, y, groups
        )
    )

    algorithms = [
        "logistic",
        "random_forest",
        "hist_gradient_boosting",
    ]

    results = []
    predictions = []

    print("=== NONLINEAR MODEL COMPARISON ===")
    print("Window:", WINDOW)
    print("Sessions:", len(data))
    print("Participants:", len(np.unique(groups)))
    print("High-risk:", int(y.sum()))

    for feature_set, features in FEATURE_SETS.items():
        print(f"\nFEATURE SET: {feature_set}")

        for algorithm in algorithms:
            oof = np.full(len(data), np.nan)

            for train, test in folds:
                if np.unique(y[train]).size != 2:
                    raise ValueError(
                        "Single-class training fold"
                    )

                model = build_model(
                    features, algorithm
                )

                model.fit(
                    data.iloc[train][features],
                    y[train],
                )

                oof[test] = model.predict_proba(
                    data.iloc[test][features]
                )[:, 1]

            if not np.isfinite(oof).all():
                raise ValueError("Invalid predictions")

            # Fixed-capacity screening:
            # identify the 24 highest-scoring sessions.
            n_select = int(np.ceil(0.20 * len(y)))
            selected = np.zeros(len(y), dtype=int)

            selected[
                np.argsort(-oof)[:n_select]
            ] = 1

            p90, r90 = diagnostic_high_recall_precision(
                y, oof
            )

            result = {
                "features": feature_set,
                "algorithm": algorithm,
                "roc_auc": roc_auc_score(y, oof),
                "pr_auc": average_precision_score(y, oof),
                "brier": brier_score_loss(y, oof),
                "precision_top20": precision_score(
                    y, selected, zero_division=0
                ),
                "recall_top20": recall_score(
                    y, selected, zero_division=0
                ),
                "diagnostic_precision_at_90recall": p90,
                "diagnostic_recall": r90,
            }

            results.append(result)

            print(
                f"{algorithm:24s}"
                f"ROC={result['roc_auc']:.3f} "
                f"PR={result['pr_auc']:.3f} "
                f"Brier={result['brier']:.3f} "
                f"P20={result['precision_top20']:.3f} "
                f"R20={result['recall_top20']:.3f} "
                f"DiagP90={p90:.3f}"
            )

            for i in range(len(data)):
                predictions.append({
                    "participant_id": data.loc[
                        i, "participant_id"
                    ],
                    "session_number": int(
                        data.loc[i, "session_number"]
                    ),
                    "window": WINDOW,
                    "features": feature_set,
                    "algorithm": algorithm,
                    "actual": int(y[i]),
                    "probability": float(oof[i]),
                })

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUT / "questset_nonlinear_comparison.csv",
        index=False,
    )

    pd.DataFrame(predictions).to_csv(
        OUT / "questset_nonlinear_oof.csv",
        index=False,
    )

    print("\n=== FINAL RESULTS ===")
    print(
        summary.sort_values(
            "pr_auc", ascending=False
        ).round(4).to_string(index=False)
    )

    print("\nResults saved.")
    print(
        "Diagnostic high-recall precision is chosen "
        "using pooled OOF outcomes and is optimistic."
    )
    print(
        "These experiments do not independently "
        "validate model selection."
    )


if __name__ == "__main__":
    main()
