
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data/processed/questset_second_generation_features.csv")
OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

BASELINE = ["1min_acceleration_std"]

ACCELERATION = [
    "1min_acceleration_3d_mean",
    "1min_acceleration_3d_std",
    "1min_acceleration_3d_p95",
]

JERK = [
    "1min_jerk_3d_mean",
    "1min_jerk_3d_std",
    "1min_jerk_3d_p95",
]

DIRECTION = [
    "1min_direction_change_mean",
    "1min_direction_change_p95",
]

ROTATION = [
    "1min_angular_speed_change_mean",
    "1min_angular_speed_change_std",
    "1min_angular_speed_change_p95",
]

FEATURE_SETS = {
    "original_acceleration": BASELINE,
    "3d_acceleration_std_only": ["1min_acceleration_3d_std"],
    "3d_acceleration": ACCELERATION,
    "3d_jerk": JERK,
    "direction_changes": DIRECTION,
    "angular_speed_changes": ROTATION,
    "3d_acceleration_plus_jerk": ACCELERATION + JERK,
    "all_advanced": ACCELERATION + JERK + DIRECTION + ROTATION,
    "original_plus_advanced": (
        BASELINE + ACCELERATION + JERK + DIRECTION + ROTATION
    ),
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


def evaluate(y, scores):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan

    return (
        roc_auc_score(y, scores),
        average_precision_score(y, scores),
    )


def main():
    df = pd.read_csv(DATA)
    df = df[df["window"] == "1min"].copy().reset_index(drop=True)

    if df["post_ssq_total"].isna().any():
        raise ValueError("Missing SSQ outcomes.")

    if df.duplicated(["participant_id", "session_number"]).any():
        raise ValueError("Duplicate sessions.")

    y = (df["post_ssq_total"] > 30).astype(int).to_numpy()
    groups = df["participant_id"].to_numpy()

    features = sorted(set(
        f for feature_set in FEATURE_SETS.values()
        for f in feature_set
    ))

    missing = sorted(set(features) - set(df.columns))
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    print("\n=== ADVANCED MOTION FEATURE COMPARISON ===")
    print("Sessions:", len(df))
    print("Participants:", len(np.unique(groups)))
    print("High-risk:", y.sum())

    # Basic feature quality checks
    quality_rows = []

    for feature in features:
        values = pd.to_numeric(df[feature], errors="coerce")
        finite = values[np.isfinite(values)]

        quality_rows.append({
            "feature": feature,
            "missing": int(values.isna().sum()),
            "nonfinite": int((~np.isfinite(values)).sum()),
            "min": finite.min() if len(finite) else np.nan,
            "median": finite.median() if len(finite) else np.nan,
            "p95": finite.quantile(0.95) if len(finite) else np.nan,
            "max": finite.max() if len(finite) else np.nan,
        })

    quality = pd.DataFrame(quality_rows)
    quality.to_csv(
        OUT / "questset_advanced_feature_quality.csv",
        index=False
    )

    print("\nFEATURE QUALITY:")
    print(quality.round(4).to_string(index=False))

    if not np.isfinite(df[features].to_numpy(dtype=float)).all():
        raise ValueError(
            "Nonfinite feature values detected. Inspect quality CSV."
        )

    cv = GroupKFold(n_splits=5)
    folds = list(cv.split(df, y, groups))

    results = []
    per_game_results = []

    predictions_table = df[[
        "participant_id", "session_number",
        "game_name", "post_ssq_total"
    ]].copy()
    predictions_table["high_risk"] = y

    print("\nOVERALL MODEL PERFORMANCE:")
    print(f"{'Model':36s} {'ROC-AUC':>9s} {'PR-AUC':>9s}")

    for name, columns in FEATURE_SETS.items():
        X = df[columns].copy()
        oof = np.full(len(df), np.nan)

        for train_idx, test_idx in folds:
            if np.unique(y[train_idx]).size < 2:
                raise ValueError("Single-class training fold.")

            model = build_model()
            model.fit(X.iloc[train_idx], y[train_idx])

            oof[test_idx] = model.predict_proba(
                X.iloc[test_idx]
            )[:, 1]

        if not np.isfinite(oof).all():
            raise ValueError(f"Incomplete predictions: {name}")

        roc, pr = evaluate(y, oof)

        results.append({
            "model": name,
            "features": len(columns),
            "roc_auc": roc,
            "pr_auc": pr,
        })

        predictions_table[name] = oof

        print(f"{name:36s} {roc:9.4f} {pr:9.4f}")

        for game, idx in df.groupby("game_name").groups.items():
            indices = np.array(list(idx))
            game_roc, game_pr = evaluate(
                y[indices], oof[indices]
            )

            per_game_results.append({
                "model": name,
                "game": game,
                "sessions": len(indices),
                "high_risk": int(y[indices].sum()),
                "roc_auc": game_roc,
                "pr_auc": game_pr,
            })

    summary = pd.DataFrame(results).sort_values(
        "pr_auc", ascending=False
    )

    print("\nRANKED BY PR-AUC:")
    print(summary.round(4).to_string(index=False))

    summary.to_csv(
        OUT / "questset_advanced_motion_comparison.csv",
        index=False
    )

    pd.DataFrame(per_game_results).to_csv(
        OUT / "questset_advanced_motion_per_game.csv",
        index=False
    )

    predictions_table.to_csv(
        OUT / "questset_advanced_motion_oof.csv",
        index=False
    )

    print("\nSaved results to:", OUT)
    print(
        "Exploratory comparison only: choosing the best "
        "configuration from these test results introduces "
        "selection bias. Final selection needs nested validation."
    )


if __name__ == "__main__":
    main()
