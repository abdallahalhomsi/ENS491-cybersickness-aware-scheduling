
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/processed/questset_second_generation_features.csv")
OUTPUT_DIR = Path("results/tables")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_SETS = {
    "game_only": ["game_name"],
    "movement_only": ["1min_acceleration_std"],
    "movement_plus_game": ["1min_acceleration_std", "game_name"],
    "game_speed_only": ["game_name", "game_speed"],
}


def build_model(features):
    numeric = [f for f in features if f == "1min_acceleration_std"]
    categorical = [f for f in features if f not in numeric]

    transforms = []

    if numeric:
        transforms.append((
            "numeric",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            numeric,
        ))

    if categorical:
        transforms.append((
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))

    return Pipeline([
        ("preprocess", ColumnTransformer(transforms)),
        ("model", LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        )),
    ])


def cross_validated_predictions(df, features):
    X = df[features]
    y = df["high_risk"].to_numpy()
    groups = df["participant_id"]

    if groups.nunique() < 5:
        return None

    cv = GroupKFold(n_splits=5)
    predictions = np.full(len(df), np.nan)

    for train_idx, test_idx in cv.split(X, y, groups):
        if len(np.unique(y[train_idx])) < 2:
            return None

        model = build_model(features)
        model.fit(X.iloc[train_idx], y[train_idx])

        predictions[test_idx] = model.predict_proba(
            X.iloc[test_idx]
        )[:, 1]

    return predictions


def evaluate(y, predictions):
    if predictions is None:
        return np.nan, np.nan

    if len(np.unique(y)) < 2:
        return np.nan, np.nan

    return (
        roc_auc_score(y, predictions),
        average_precision_score(y, predictions),
    )


def main():
    df = pd.read_csv(DATA_PATH)
    df = df[df["window"] == "1min"].copy().reset_index(drop=True)

    if df["post_ssq_total"].isna().any():
        raise ValueError("Missing SSQ labels must be investigated.")

    if df.duplicated(["participant_id", "session_number"]).any():
        raise ValueError("Duplicate sessions detected.")

    df["high_risk"] = (df["post_ssq_total"] > 30).astype(int)

    print("\n=== QUESTSET GAME-CONFOUNDING ANALYSIS ===")
    print("Sessions:", len(df))
    print("Participants:", df["participant_id"].nunique())
    print("High-risk:", df["high_risk"].sum())

    # Experiment 1: Distribution by game
    game_summary = df.groupby("game_name").agg(
        sessions=("high_risk", "size"),
        participants=("participant_id", "nunique"),
        high_risk=("high_risk", "sum"),
        mean_post_ssq=("post_ssq_total", "mean"),
        mean_delta_ssq=("delta_ssq_total", "mean"),
        mean_acceleration=("1min_acceleration_std", "mean"),
    ).reset_index()

    game_summary["risk_rate"] = (
        game_summary["high_risk"] / game_summary["sessions"]
    )

    print("\n1. GAME DISTRIBUTION")
    print(game_summary.round(4).to_string(index=False))

    game_summary.to_csv(
        OUTPUT_DIR / "questset_game_risk_distribution.csv",
        index=False,
    )

    # Experiment 2: Compare models with identical grouped folds
    print("\n2. OVERALL MODEL COMPARISON")

    comparison = []
    predictions_table = df[[
        "participant_id", "session_number", "game_name",
        "post_ssq_total", "high_risk",
    ]].copy()

    for name, features in FEATURE_SETS.items():
        predictions = cross_validated_predictions(df, features)
        roc, pr = evaluate(df["high_risk"], predictions)

        comparison.append({
            "model": name,
            "roc_auc": roc,
            "pr_auc": pr,
        })

        if predictions is not None:
            predictions_table[name] = predictions

        print(f"{name}: ROC-AUC={roc:.4f}, PR-AUC={pr:.4f}")

    pd.DataFrame(comparison).to_csv(
        OUTPUT_DIR / "questset_game_model_comparison.csv",
        index=False,
    )

    predictions_table.to_csv(
        OUTPUT_DIR / "questset_game_oof_predictions.csv",
        index=False,
    )

    # Experiment 3: Per-game held-out predictions
    print("\n3. PERFORMANCE SEPARATELY BY GAME")
    per_game_results = []

    for game, subset in predictions_table.groupby("game_name"):
        for name in FEATURE_SETS:
            if name not in subset:
                continue

            roc, pr = evaluate(
                subset["high_risk"].to_numpy(),
                subset[name].to_numpy(),
            )

            per_game_results.append({
                "game": game,
                "model": name,
                "high_risk": int(subset["high_risk"].sum()),
                "roc_auc": roc,
                "pr_auc": pr,
            })

            print(
                f"{game} | {name} | "
                f"ROC={roc:.4f} | PR={pr:.4f}"
            )

    pd.DataFrame(per_game_results).to_csv(
        OUTPUT_DIR / "questset_per_game_performance.csv",
        index=False,
    )

    # Experiment 4: Train/test entirely within each game
    print("\n4. WITHIN-GAME MOVEMENT VALIDATION")
    within_game_results = []

    for game, subset in df.groupby("game_name"):
        subset = subset.reset_index(drop=True)

        if (
            subset["high_risk"].nunique() < 2
            or subset["participant_id"].nunique() < 5
        ):
            roc, pr = np.nan, np.nan
        else:
            predictions = cross_validated_predictions(
                subset, ["1min_acceleration_std"]
            )
            roc, pr = evaluate(
                subset["high_risk"].to_numpy(),
                predictions,
            )

        within_game_results.append({
            "game": game,
            "sessions": len(subset),
            "high_risk": int(subset["high_risk"].sum()),
            "roc_auc": roc,
            "pr_auc": pr,
        })

        print(f"{game}: ROC-AUC={roc:.4f}, PR-AUC={pr:.4f}")

    pd.DataFrame(within_game_results).to_csv(
        OUTPUT_DIR / "questset_within_game_validation.csv",
        index=False,
    )

    print("\nAnalysis complete. Results saved in results/tables/")
    print("NaN means the metric could not be evaluated.")


if __name__ == "__main__":
    main()
