
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

sys.path.insert(0, "src/models")

from compare_temporal_rotation_features import (
    BASELINE,
    ROTATION,
)

SOURCE = Path(
    "data/processed/questset_expanded_features.csv"
)

OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

CONTEXT_NUMERIC = [
    "pre_ssq_total",
    "age",
    "vr_experience",
    "gaming_experience",
    "session_number",
]

CONTEXT_CATEGORICAL = ["game_name"]

MOTION = BASELINE + ROTATION

MODEL_SETS = {
    "movement_baseline": BASELINE,
    "movement_rotation": MOTION,
    "context_only": (
        CONTEXT_NUMERIC + CONTEXT_CATEGORICAL
    ),
    "context_movement": (
        CONTEXT_NUMERIC
        + CONTEXT_CATEGORICAL
        + MOTION
    ),
}

TARGET_RECALL = 0.90


def make_model(features):
    categorical = [
        f for f in features
        if f in CONTEXT_CATEGORICAL
    ]

    numeric = [
        f for f in features
        if f not in categorical
    ]

    transformers = []

    if numeric:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="median"
            )),
            ("scaler", StandardScaler()),
        ])

        transformers.append((
            "numeric", numeric_pipeline, numeric
        ))

    if categorical:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="most_frequent"
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            )),
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical,
        ))

    preprocessing = ColumnTransformer(
        transformers=transformers
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        )),
    ])


def choose_threshold(y, scores):
    """
    Retrospective threshold computed ONLY
    using inner out-of-fold training predictions.
    """
    positives = np.sort(
        scores[y == 1]
    )[::-1]

    if len(positives) == 0:
        raise ValueError(
            "No positive training outcomes"
        )

    required = int(np.ceil(
        TARGET_RECALL * len(positives)
    ))

    return float(positives[required - 1])


def inner_training_threshold(train_df, features):
    y = train_df["target"].to_numpy()
    groups = train_df["participant_id"].to_numpy()

    inner_cv = GroupKFold(n_splits=4)
    scores = np.full(len(train_df), np.nan)

    for inner_train, inner_valid in inner_cv.split(
        train_df, y, groups
    ):
        if len(np.unique(y[inner_train])) != 2:
            raise ValueError(
                "Inner training fold has one class"
            )

        model = make_model(features)

        model.fit(
            train_df.iloc[inner_train][features],
            y[inner_train],
        )

        scores[inner_valid] = model.predict_proba(
            train_df.iloc[inner_valid][features]
        )[:, 1]

    if not np.isfinite(scores).all():
        raise ValueError(
            "Incomplete inner OOF predictions"
        )

    return choose_threshold(y, scores)


def evaluate(data, dataset_name, model_name, features):
    y = data["target"].to_numpy()
    groups = data["participant_id"].to_numpy()

    outer_cv = GroupKFold(n_splits=5)

    probabilities = np.full(len(data), np.nan)
    decisions = np.full(len(data), -1, dtype=int)
    thresholds = np.full(len(data), np.nan)
    fold_ids = np.full(len(data), -1, dtype=int)

    for fold, (train, test) in enumerate(
        outer_cv.split(data, y, groups), 1
    ):
        if set(groups[train]) & set(groups[test]):
            raise ValueError("Participant leakage")

        training = data.iloc[train]

        threshold = inner_training_threshold(
            training, features
        )

        model = make_model(features)

        model.fit(
            training[features],
            y[train],
        )

        test_scores = model.predict_proba(
            data.iloc[test][features]
        )[:, 1]

        probabilities[test] = test_scores
        decisions[test] = (
            test_scores >= threshold
        ).astype(int)

        thresholds[test] = threshold
        fold_ids[test] = fold

    if not np.isfinite(probabilities).all():
        raise ValueError("Missing OOF predictions")

    if not np.isfinite(thresholds).all():
        raise ValueError("Missing thresholds")

    if (decisions < 0).any():
        raise ValueError("Missing decisions")

    tn, fp, fn, tp = confusion_matrix(
        y, decisions, labels=[0, 1]
    ).ravel()

    summary = {
        "dataset": dataset_name,
        "model": model_name,
        "sessions": len(data),
        "participants": data.participant_id.nunique(),
        "positives": int(y.sum()),
        "roc_auc": roc_auc_score(
            y, probabilities
        ),
        "pr_auc": average_precision_score(
            y, probabilities
        ),
        "brier": brier_score_loss(
            y, probabilities
        ),
        "precision": precision_score(
            y, decisions, zero_division=0
        ),
        "recall": recall_score(
            y, decisions, zero_division=0
        ),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }

    predictions = data[[
        "participant_id",
        "session_number",
        "game_name",
        "cohort",
        "pre_ssq_total",
        "post_ssq_total",
        "target",
    ]].copy()

    predictions["dataset"] = dataset_name
    predictions["model"] = model_name
    predictions["fold"] = fold_ids
    predictions["score"] = probabilities
    predictions["threshold"] = thresholds
    predictions["predicted"] = decisions

    return summary, predictions


def main():
    data = pd.read_csv(SOURCE)
    data = data[
        data["window"] == "3min"
    ].copy()

    data["target"] = (
        data["post_ssq_total"] > 30
    ).astype(int)

    required = set(
        f
        for features in MODEL_SETS.values()
        for f in features
    )

    if required - set(data.columns):
        raise ValueError(
            f"Missing features: {required - set(data.columns)}"
        )

    if data.duplicated([
        "participant_id", "session_number"
    ]).any():
        raise ValueError("Duplicate sessions")

    if data["post_ssq_total"].isna().any():
        raise ValueError("Missing outcome labels")

    if data["participant_id"].isna().any():
        raise ValueError("Missing participant IDs")

    datasets = {
        "complete_only": data[
            data.cohort == "complete"
        ].copy(),

        "expanded": data.copy(),
    }

    all_results = []
    all_predictions = []

    for dataset_name, subset in datasets.items():
        subset = subset.sort_values([
            "participant_id", "session_number"
        ]).reset_index(drop=True)

        print(f"\n=== {dataset_name.upper()} ===")
        print("Sessions:", len(subset))
        print(
            "Participants:",
            subset.participant_id.nunique()
        )
        print(
            "High-risk:",
            int(subset.target.sum())
        )

        for model_name, features in MODEL_SETS.items():
            print("Evaluating:", model_name, flush=True)

            summary, predictions = evaluate(
                subset,
                dataset_name,
                model_name,
                features,
            )

            all_results.append(summary)
            all_predictions.append(predictions)

    results = pd.DataFrame(all_results)
    predictions = pd.concat(
        all_predictions, ignore_index=True
    )

    print("\n=== OVERALL RESULTS ===")
    print(
        results.round(4).to_string(index=False)
    )

    print("\n=== EXPANDED DATASET: COHORT PERFORMANCE ===")

    expanded = predictions[
        predictions.dataset == "expanded"
    ].copy()

    rows = []

    for (model, cohort), group in expanded.groupby(
        ["model", "cohort"]
    ):
        y = group.target.to_numpy()
        pred = group.predicted.to_numpy()

        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()

        rows.append({
            "model": model,
            "cohort": cohort,
            "sessions": len(group),
            "positives": int(y.sum()),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "precision": precision_score(
                y, pred, zero_division=0
            ),
            "recall": recall_score(
                y, pred, zero_division=0
            ),
        })

    cohort_results = pd.DataFrame(rows)

    print(
        cohort_results.round(4).to_string(index=False)
    )

    results.to_csv(
        OUT / "questset_expanded_model_comparison.csv",
        index=False,
    )

    cohort_results.to_csv(
        OUT / "questset_expanded_cohort_comparison.csv",
        index=False,
    )

    predictions.to_csv(
        OUT / "questset_expanded_model_oof.csv",
        index=False,
    )

    print("\nSaved all three result files.")
    print(
        "Thresholds selected from inner training folds."
    )
    print(
        "Exploratory evaluation; no external validation."
    )


if __name__ == "__main__":
    main()
