
"""Questset endpoint feasibility study for Markov model development.

Uses Kennedy-corrected labels and existing movement features.
Participant-grouped cross-validation; exploratory, not Markov calibration.

Run:
    python3 -m src.markov.endpoint_feasibility
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)


ROOT = Path("data/processed")
OUT = Path("results/markov")
OUT.mkdir(parents=True, exist_ok=True)

KEY = ["participant_id", "session_number"]

LABELS = ROOT / "questset_sessions_with_ssq_kennedy.csv"
FEATURES = ROOT / "questset_expanded_features.csv"

WINDOW_FEATURES = {
    "1min": [
        "1min_acceleration_3d_std",
        "1min_jerk_3d_std",
        "1min_angular_velocity_mean",
        "1min_angular_velocity_std",
        "1min_direction_change_mean",
    ],
    "3min": [
        "3min_acceleration_3d_std",
        "3min_jerk_3d_std",
        "3min_angular_velocity_mean",
        "3min_angular_velocity_std",
        "3min_direction_change_mean",
    ],
}

BASE_NUMERIC = ["pre_ssq_total"]
CATEGORICAL = ["game_name"]


def load_data():
    labels = pd.read_csv(LABELS)
    movement = pd.read_csv(FEATURES)

    if labels.duplicated(KEY).any():
        raise ValueError("Duplicate Kennedy session labels")

    if movement.duplicated(KEY + ["window"]).any():
        raise ValueError("Duplicate movement window rows")

    if set(movement["window"]) - {"1min", "3min", "5min"}:
        raise ValueError("Unexpected window labels")

    # Remove ALL legacy endpoint fields before merging.
    drop_cols = [
        c for c in movement.columns
        if c in {
            "cohort",
            "pre_ssq_total",
            "post_ssq_total",
            "delta_ssq_total",
            "high_risk",
        }
    ]
    movement = movement.drop(columns=drop_cols)

    wanted = KEY + [
        "cohort",
        "pre_ssq_total",
        "post_ssq_total",
        "high_risk",
    ]

    data = movement.merge(
        labels[wanted],
        on=KEY,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if not data["_merge"].eq("both").all():
        raise ValueError(
            "Some feature rows lack Kennedy labels"
        )

    data = data.drop(columns=["_merge"])

    data["kennedy_delta"] = (
        data["post_ssq_total"]
        - data["pre_ssq_total"]
    )

    if data[
        ["pre_ssq_total", "post_ssq_total", "kennedy_delta"]
    ].isna().any().any():
        raise ValueError("Missing Kennedy target values")

    if not (
        data["high_risk"].astype(int)
        == data["post_ssq_total"].gt(30).astype(int)
    ).all():
        raise ValueError("Kennedy risk label mismatch")

    return data


def make_model(numeric):
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(
            strategy="most_frequent"
        )),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore"
        )),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, CATEGORICAL),
    ])

    return Pipeline([
        ("preprocess", preprocessor),
        ("ridge", Ridge(alpha=10.0)),
    ])


def evaluate(data, window, model_name, numeric):
    subset = data[
        data["window"].eq(window)
    ].copy().reset_index(drop=True)

    groups = subset["participant_id"].to_numpy()
    target = subset["kennedy_delta"].to_numpy()

    cv = GroupKFold(n_splits=5)
    oof = np.full(len(subset), np.nan)

    for train, test in cv.split(
        subset, target, groups
    ):
        if (
            set(groups[train])
            & set(groups[test])
        ):
            raise AssertionError("Participant leakage")

        model = make_model(numeric)

        columns = numeric + CATEGORICAL

        model.fit(
            subset.iloc[train][columns],
            target[train],
        )

        oof[test] = model.predict(
            subset.iloc[test][columns]
        )

    if not np.isfinite(oof).all():
        raise AssertionError("Invalid OOF predictions")

    predictions = subset[
        KEY + [
            "cohort", "window", "game_name",
            "pre_ssq_total", "post_ssq_total",
            "kennedy_delta",
        ]
    ].copy()

    predictions["model"] = model_name
    predictions["predicted_delta"] = oof

    result = {
        "window": window,
        "model": model_name,
        "sessions": len(subset),
        "participants": len(np.unique(groups)),
        "mean_delta": float(target.mean()),
        "mae": mean_absolute_error(target, oof),
        "r2": r2_score(target, oof),
    }

    return result, predictions


def main():
    data = load_data()

    data.to_csv(
        OUT / "kennedy_aligned_movement_features.csv",
        index=False,
    )

    print("\n=== KENNEDY LABEL ALIGNMENT ===")

    for window, group in data.groupby("window"):
        print(
            window,
            "| sessions:", len(group),
            "| participants:", group.participant_id.nunique(),
            "| high-risk:", int(group.high_risk.sum()),
        )

    results = []
    predictions = []

    for window, motion_features in WINDOW_FEATURES.items():
        missing = set(motion_features) - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing {window} features: {missing}"
            )

        for name, features in [
            ("pre_ssq_game", BASE_NUMERIC),
            ("pre_ssq_game_motion", BASE_NUMERIC + motion_features),
        ]:
            summary, pred = evaluate(
                data, window, name, features
            )

            results.append(summary)
            predictions.append(pred)

    summary = pd.DataFrame(results)

    oof = pd.concat(
        predictions, ignore_index=True
    )

    summary.to_csv(
        OUT / "endpoint_feasibility_summary.csv",
        index=False,
    )

    oof.to_csv(
        OUT / "endpoint_feasibility_oof.csv",
        index=False,
    )

    print("\n=== ENDPOINT FEASIBILITY RESULTS ===")
    print(summary.round(4).to_string(index=False))

    print("\nSaved:")
    print(" - kennedy_aligned_movement_features.csv")
    print(" - endpoint_feasibility_summary.csv")
    print(" - endpoint_feasibility_oof.csv")

    print("\nInterpretation:")
    print(
        "Lower MAE and higher R2 indicate better "
        "held-out endpoint prediction."
    )
    print(
        "This does not validate hidden trajectories "
        "or identify network-to-sickness effects."
    )


if __name__ == "__main__":
    main()
