
from pathlib import Path
from zipfile import ZipFile
import re

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
)

ARCHIVE = (
    Path.home()
    / "Desktop/Grad/DENSE FMS"
    / "2025_Cybersickness_dataset-main.zip"
)

AUDIT = Path(
    "results/tables/dense_fms_progression_audit.csv"
)

OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

COLS = [
    "time", "fms",
    "accel_x", "accel_y", "accel_z",
    "angular_x", "angular_y", "angular_z",
    "gender", "mssq", "age",
]


def extract_motion(df):
    # Only measurements before the 60-second cutoff.
    df = df.iloc[:420].copy()

    for col in COLS[:8]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df["time"] -= df["time"].iloc[0]
    df = df[
        (df["time"] >= 0)
        & (df["time"] < 60)
    ].copy()

    if len(df) < 100:
        raise ValueError("Insufficient first-minute data")

    features = {}

    signals = {
        "accel": np.linalg.norm(
            df[["accel_x", "accel_y", "accel_z"]]
            .to_numpy(dtype=float),
            axis=1,
        ),
        "angular": np.linalg.norm(
            df[["angular_x", "angular_y", "angular_z"]]
            .to_numpy(dtype=float),
            axis=1,
        ),
    }

    t = df["time"].to_numpy(dtype=float)

    for name, values in signals.items():
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite movement data")

        features[f"{name}_mean"] = float(
            np.mean(values)
        )
        features[f"{name}_std"] = float(
            np.std(values)
        )
        features[f"{name}_p90"] = float(
            np.percentile(values, 90)
        )

        early = values[t < 30]
        late = values[t >= 30]

        if len(early) == 0 or len(late) == 0:
            raise ValueError("Missing half-window")

        features[f"{name}_early_late"] = float(
            np.mean(late) - np.mean(early)
        )

        # Variation between consecutive 10-second
        # blocks of the first observation minute.
        blocks = [
            values[(t >= start) & (t < start + 10)]
            for start in range(0, 60, 10)
        ]

        if any(len(block) == 0 for block in blocks):
            raise ValueError("Missing 10-second block")

        block_means = np.array([
            np.mean(block) for block in blocks
        ])

        features[f"{name}_block_std"] = float(
            np.std(block_means)
        )

    return features


def build_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=0.1,
            max_iter=3000,
            random_state=42,
        )),
    ])


def main():
    audit = pd.read_csv(AUDIT)

    if audit["file"].duplicated().any():
        raise ValueError("Duplicate filenames in audit")

    feature_rows = []

    with ZipFile(ARCHIVE) as archive:
        members = {
            Path(name).name: name
            for name in archive.namelist()
            if "/Dataset/" in name
            and name.lower().endswith(".csv")
        }

        if len(members) != 428:
            raise ValueError("Unexpected archive members")

        for row in audit.itertuples():
            with archive.open(members[row.file]) as handle:
                df = pd.read_csv(
                    handle,
                    header=None,
                    names=COLS,
                )

            features = extract_motion(df)
            features["file"] = row.file
            feature_rows.append(features)

    features = pd.DataFrame(feature_rows)

    data = audit.merge(
        features,
        on="file",
        validate="one_to_one",
    )

    # A five-point increase is impossible for
    # recordings already above FMS 15.
    data = data[
        (data["fms_60"] <= 15)
        & data["fms_60"].notna()
        & data["future_change_60_120"].notna()
    ].copy().reset_index(drop=True)

    data["target"] = (
        data["future_change_60_120"] >= 5
    ).astype(int)

    motion_features = [
        col for col in data.columns
        if col.startswith(("accel_", "angular_"))
    ]

    feature_sets = {
        "fms_baseline": ["fms_60"],
        "movement_only": motion_features,
        "fms_plus_movement": (
            ["fms_60"] + motion_features
        ),
    }

    y = data["target"].to_numpy()
    groups = data["participant_id"].to_numpy()

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    folds = list(cv.split(data, y, groups))

    print("=== DENSE-FMS EARLY PREDICTION ===")
    print("Eligible recordings:", len(data))
    print("Participants:", len(np.unique(groups)))
    print("Positive outcomes:", int(y.sum()))
    print("Positive prevalence:", round(y.mean(), 4))
    print("Movement features:", len(motion_features))

    for fold, (_, test) in enumerate(folds, 1):
        print(
            f"Fold {fold}: "
            f"sessions={len(test)} "
            f"positives={int(y[test].sum())}"
        )

    summary = []
    predictions = []

    for name, cols in feature_sets.items():
        oof = np.full(len(data), np.nan)

        for train, test in folds:
            if set(groups[train]) & set(groups[test]):
                raise ValueError("Participant leakage")

            if np.unique(y[train]).size != 2:
                raise ValueError("Single-class training fold")

            model = build_model()

            model.fit(
                data.iloc[train][cols],
                y[train],
            )

            oof[test] = model.predict_proba(
                data.iloc[test][cols]
            )[:, 1]

        if not np.isfinite(oof).all():
            raise ValueError("Incomplete OOF predictions")

        # Exploratory fixed screening capacity:
        # flag the top 40% of recordings.
        n_select = int(np.ceil(0.40 * len(data)))
        selected = np.zeros(len(data), dtype=int)
        selected[np.argsort(-oof)[:n_select]] = 1

        result = {
            "model": name,
            "roc_auc": roc_auc_score(y, oof),
            "pr_auc": average_precision_score(y, oof),
            "brier": brier_score_loss(y, oof),
            "precision_top40": precision_score(
                y, selected, zero_division=0
            ),
            "recall_top40": recall_score(
                y, selected, zero_division=0
            ),
        }

        summary.append(result)

        for i in range(len(data)):
            predictions.append({
                "file": data.loc[i, "file"],
                "participant_id": data.loc[
                    i, "participant_id"
                ],
                "fms_60": data.loc[i, "fms_60"],
                "future_change": data.loc[
                    i, "future_change_60_120"
                ],
                "actual": int(y[i]),
                "model": name,
                "probability": float(oof[i]),
            })

    results = pd.DataFrame(summary)

    results.to_csv(
        OUT / "dense_fms_early_prediction_comparison.csv",
        index=False,
    )

    pd.DataFrame(predictions).to_csv(
        OUT / "dense_fms_early_prediction_oof.csv",
        index=False,
    )

    print("\n=== FINAL COMPARISON ===")
    print(results.round(4).to_string(index=False))

    print("\nSaved comparison and OOF predictions.")
    print(
        "Exploratory within-dataset evaluation; "
        "not Questset external validation."
    )


if __name__ == "__main__":
    main()
