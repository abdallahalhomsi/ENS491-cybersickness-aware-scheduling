
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, "src/models")

import compare_expanded_questset_models as previous
from compare_temporal_rotation_features import BASELINE, ROTATION

OUT = Path("results/tables")
MOTION = BASELINE + ROTATION

CONTEXT_NUMERIC = [
    "pre_ssq_total",
    "age",
    "vr_experience",
    "gaming_experience",
    "session_number",
]


class GameNormalizer(BaseEstimator, TransformerMixin):
    """
    Learn game-specific movement statistics
    from training data only.

    The fitted transformer is applied unchanged
    to validation/test participants.
    """

    def __init__(self, motion_features, include_context=False):
        self.motion_features = motion_features
        self.include_context = include_context

    def fit(self, X, y=None):
        X = X.copy()

        self.global_mean_ = X[
            self.motion_features
        ].mean()

        self.global_std_ = X[
            self.motion_features
        ].std(ddof=0).replace(0, 1).fillna(1)

        self.game_mean_ = X.groupby(
            "game_name"
        )[self.motion_features].mean()

        self.game_std_ = X.groupby(
            "game_name"
        )[self.motion_features].std(ddof=0)

        self.game_std_ = (
            self.game_std_.replace(0, 1).fillna(1)
        )

        return self

    def transform(self, X):
        X = X.copy()
        result = pd.DataFrame(index=X.index)

        for col in self.motion_features:
            means = X["game_name"].map(
                self.game_mean_[col]
            ).fillna(self.global_mean_[col])

            stds = X["game_name"].map(
                self.game_std_[col]
            ).fillna(self.global_std_[col])

            result[f"normalized_{col}"] = (
                X[col] - means
            ) / stds

        if self.include_context:
            for col in CONTEXT_NUMERIC:
                result[col] = X[col]

            result["game_name"] = X["game_name"]

        return result


def make_normalized_model(
    motion_features,
    include_context=False,
):
    normalized = [
        f"normalized_{col}"
        for col in motion_features
    ]

    numeric = normalized.copy()

    if include_context:
        numeric += CONTEXT_NUMERIC

    transformers = [
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="median"
                )),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        )
    ]

    if include_context:
        transformers.append((
            "game",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            ["game_name"],
        ))

    return Pipeline([
        (
            "game_normalizer",
            GameNormalizer(
                motion_features,
                include_context,
            ),
        ),
        (
            "preprocessing",
            ColumnTransformer(transformers),
        ),
        (
            "classifier",
            LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=5000,
                random_state=42,
            ),
        ),
    ])


def main():
    data = pd.read_csv(
        "data/processed/questset_expanded_features.csv"
    )

    data = data[
        data.window == "3min"
    ].copy()

    data["target"] = (
        data.post_ssq_total > 30
    ).astype(int)

    datasets = {
        "complete_only": data[
            data.cohort == "complete"
        ].copy(),
        "expanded": data.copy(),
    }

    experiments = {
        "game_normalized_baseline": (
            BASELINE, False
        ),
        "game_normalized_rotation": (
            MOTION, False
        ),
        "game_normalized_context": (
            MOTION, True
        ),
    }

    original_builder = previous.make_model

    results = []
    predictions = []

    try:
        for dataset_name, subset in datasets.items():
            subset = subset.sort_values([
                "participant_id",
                "session_number",
            ]).reset_index(drop=True)

            print(f"\n=== {dataset_name.upper()} ===", flush=True)

            for name, (motion, context) in experiments.items():
                print("Evaluating:", name, flush=True)

                # Reuse the previous nested participant-grouped
                # evaluation and training-only threshold selection.
                # The builder is replaced only in this process.
                def model_builder(
                    features,
                    motion=motion,
                    context=context,
                ):
                    return make_normalized_model(
                        motion,
                        context,
                    )

                previous.make_model = model_builder

                required = (
                    ["game_name"]
                    + motion
                    + (CONTEXT_NUMERIC if context else [])
                )

                summary, pred = previous.evaluate(
                    subset,
                    dataset_name,
                    name,
                    required,
                )

                results.append(summary)
                predictions.append(pred)

    finally:
        previous.make_model = original_builder

    results = pd.DataFrame(results)
    predictions = pd.concat(
        predictions, ignore_index=True
    )

    print("\n=== GAME-NORMALIZED RESULTS ===")
    print(
        results.round(4).to_string(index=False)
    )

    print("\n=== EXPANDED COHORT BREAKDOWN ===")

    expanded = predictions[
        predictions.dataset == "expanded"
    ].copy()

    cohort_rows = []

    for (model, cohort), group in expanded.groupby(
        ["model", "cohort"]
    ):
        actual = group.target.to_numpy()
        predicted = group.predicted.to_numpy()

        tp = int(((actual == 1) & (predicted == 1)).sum())
        fp = int(((actual == 0) & (predicted == 1)).sum())
        fn = int(((actual == 1) & (predicted == 0)).sum())
        tn = int(((actual == 0) & (predicted == 0)).sum())

        cohort_rows.append({
            "model": model,
            "cohort": cohort,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn) if tp + fn else 0,
        })

    cohorts = pd.DataFrame(cohort_rows)
    print(cohorts.round(4).to_string(index=False))

    results.to_csv(
        OUT / "questset_game_normalized_comparison.csv",
        index=False,
    )

    predictions.to_csv(
        OUT / "questset_game_normalized_oof.csv",
        index=False,
    )

    cohorts.to_csv(
        OUT / "questset_game_normalized_cohorts.csv",
        index=False,
    )

    print("\nSaved game-normalized evaluation files.")
    print("Exploratory evaluation only.")


if __name__ == "__main__":
    main()
