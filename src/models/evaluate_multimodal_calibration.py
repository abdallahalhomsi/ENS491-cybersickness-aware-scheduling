
import numpy as np
import pandas as pd

from pathlib import Path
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

MOVEMENT = ["1min_acceleration_3d_std"]

TRAFFIC = [
    "packet_rate_total",
    "bitrate_mbps_dl",
    "packet_size_std",
    "packet_rate_1s_std",
    "interarrival_std",
]

NUMERIC = MOVEMENT + TRAFFIC + ["pre_ssq_total"]

CATEGORICAL = [
    "vr_experience",
    "gaming_experience",
    "game_name",
    "game_speed",
]

FEATURE_SETS = {
    "movement_only": MOVEMENT,
    "movement_context": MOVEMENT + [
        "pre_ssq_total",
        "vr_experience",
        "gaming_experience",
        "game_name",
        "game_speed",
    ],
    "full_multimodal": NUMERIC + CATEGORICAL,
}


def make_model(features, balanced):
    transformers = []

    numeric = [f for f in features if f in NUMERIC]
    categorical = [f for f in features if f in CATEGORICAL]

    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ))

    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))

    return Pipeline([
        ("preprocess", ColumnTransformer(transformers)),
        ("model", LogisticRegression(
            C=0.1,
            class_weight="balanced" if balanced else None,
            max_iter=5000,
            random_state=42,
        )),
    ])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibrated_predictions(X, y, groups, train, test, features):
    """
    Build inner grouped out-of-fold predictions on outer
    training data. Fit a sigmoid calibration model on them.
    Never use the outer test outcomes for calibration.
    """
    X_train = X.iloc[train].reset_index(drop=True)
    y_train = y[train]
    g_train = groups[train]

    inner_cv = GroupKFold(n_splits=4)
    inner_predictions = np.full(len(train), np.nan)

    for inner_train, inner_valid in inner_cv.split(
        X_train, y_train, g_train
    ):
        if np.unique(y_train[inner_train]).size < 2:
            raise ValueError("Single-class inner training fold")

        model = make_model(features, balanced=True)
        model.fit(
            X_train.iloc[inner_train],
            y_train[inner_train],
        )
        inner_predictions[inner_valid] = model.predict_proba(
            X_train.iloc[inner_valid]
        )[:, 1]

    if not np.isfinite(inner_predictions).all():
        raise ValueError("Incomplete inner OOF predictions")

    calibrator = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=42,
    )
    calibrator.fit(
        logit(inner_predictions).reshape(-1, 1),
        y_train,
    )

    final_model = make_model(features, balanced=True)
    final_model.fit(X.iloc[train], y_train)

    raw_test = final_model.predict_proba(
        X.iloc[test]
    )[:, 1]

    return calibrator.predict_proba(
        logit(raw_test).reshape(-1, 1)
    )[:, 1]


def main():
    motion = pd.read_csv(
        ROOT / "questset_second_generation_features.csv"
    )
    traffic = pd.read_csv(
        ROOT / "questset_full_traffic_features.csv"
    )

    motion = motion[motion["window"] == "1min"].copy()
    traffic = traffic[traffic["window"] == "1min"].copy()

    if motion.duplicated(KEYS).any() or traffic.duplicated(KEYS).any():
        raise ValueError("Duplicate session/window keys")

    traffic = traffic[KEYS + TRAFFIC]

    df = motion.merge(
        traffic,
        on=KEYS,
        validate="one_to_one",
        how="inner",
    ).reset_index(drop=True)

    if len(df) != len(motion):
        raise ValueError("Unmatched traffic sessions")

    if df["post_ssq_total"].isna().any():
        raise ValueError("Missing outcomes")

    y = (df["post_ssq_total"] > 30).astype(int).to_numpy()
    groups = df["participant_id"].to_numpy()

    outer_folds = list(
        GroupKFold(n_splits=5).split(df, y, groups)
    )

    predictions = df[
        KEYS + ["game_name", "post_ssq_total"]
    ].copy()
    predictions["high_risk"] = y

    results = []

    for feature_name, features in FEATURE_SETS.items():
        for method in ["unweighted", "balanced", "calibrated"]:
            oof = np.full(len(df), np.nan)

            for train, test in outer_folds:
                if method == "calibrated":
                    oof[test] = calibrated_predictions(
                        df[features],
                        y,
                        groups,
                        train,
                        test,
                        features,
                    )
                else:
                    model = make_model(
                        features,
                        balanced=(method == "balanced"),
                    )
                    model.fit(
                        df.iloc[train][features], y[train]
                    )
                    oof[test] = model.predict_proba(
                        df.iloc[test][features]
                    )[:, 1]

            if not np.isfinite(oof).all():
                raise ValueError("Incomplete predictions")

            name = f"{feature_name}_{method}"
            predictions[name] = oof

            # Fixed decision threshold for comparison only.
            binary = (oof >= 0.5).astype(int)

            results.append({
                "model": feature_name,
                "method": method,
                "roc_auc": roc_auc_score(y, oof),
                "pr_auc": average_precision_score(y, oof),
                "brier": brier_score_loss(y, oof),
                "precision_05": precision_score(
                    y, binary, zero_division=0
                ),
                "recall_05": recall_score(
                    y, binary, zero_division=0
                ),
                "mean_probability": np.mean(oof),
                "max_probability": np.max(oof),
            })

    # Fold-wise reference: training prevalence only.
    baseline = np.full(len(df), np.nan)

    for train, test in outer_folds:
        baseline[test] = y[train].mean()

    print("\n=== CALIBRATION EXPERIMENT ===")
    print("Sessions:", len(df))
    print("High-risk:", int(y.sum()))
    print("Observed prevalence:", round(y.mean(), 4))
    print(
        "Fold-wise prevalence Brier:",
        round(brier_score_loss(y, baseline), 4)
    )
    print(
        "Global constant-prevalence Brier (descriptive):",
        round(y.mean() * (1 - y.mean()), 4)
    )

    results = pd.DataFrame(results)
    print("\nRESULTS:")
    print(results.round(4).to_string(index=False))

    results.to_csv(
        OUT / "questset_multimodal_calibration_comparison.csv",
        index=False,
    )
    predictions.to_csv(
        OUT / "questset_multimodal_calibration_oof.csv",
        index=False,
    )

    print("\nSaved calibration comparison and OOF predictions.")
    print(
        "These are exploratory model comparisons, not "
        "an independently selected final model."
    )


if __name__ == "__main__":
    main()
