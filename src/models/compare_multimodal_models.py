
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    brier_score_loss, precision_score, recall_score
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path("data/processed")
OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

WINDOW = "1min"
KEYS = ["participant_id", "session_number", "window"]

movement = [
    "1min_acceleration_3d_std"
]

traffic = [
    "packet_rate_total",
    "bitrate_mbps_dl",
    "packet_size_std",
    "packet_rate_1s_std",
    "interarrival_std",
]

user_numeric = ["pre_ssq_total"]
user_categorical = ["vr_experience", "gaming_experience"]
game = ["game_name", "game_speed"]

FEATURE_SETS = {
    "prevalence_baseline": [],
    "game_only": ["game_name"],
    "movement_only": movement,
    "traffic_only": traffic,
    "user_only": user_numeric + user_categorical,
    "game_context": user_numeric + user_categorical + game,
    "movement_traffic": movement + traffic,
    "movement_context": movement + user_numeric
                        + user_categorical + game,
    "full_multimodal": movement + traffic + user_numeric
                       + user_categorical + game,
}


def make_model(features):
    numeric = [
        c for c in features
        if c in movement + traffic + user_numeric
    ]
    categorical = [c for c in features if c not in numeric]
    transforms = []

    if numeric:
        transforms.append((
            "numeric",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            numeric
        ))

    if categorical:
        transforms.append((
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical
        ))

    return Pipeline([
        ("features", ColumnTransformer(transforms)),
        ("model", LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        ))
    ])


def main():
    motion_df = pd.read_csv(
        ROOT / "questset_second_generation_features.csv"
    )
    traffic_df = pd.read_csv(
        ROOT / "questset_full_traffic_features.csv"
    )

    motion_df = motion_df[motion_df["window"] == WINDOW].copy()
    traffic_df = traffic_df[traffic_df["window"] == WINDOW].copy()

    for label, frame in [
        ("movement", motion_df),
        ("traffic", traffic_df)
    ]:
        if frame.duplicated(KEYS).any():
            raise ValueError(f"Duplicate keys in {label}")

    traffic_columns = KEYS + traffic + ["game_name"]
    traffic_df = traffic_df[traffic_columns].rename(
        columns={"game_name": "traffic_game_name"}
    )

    df = motion_df.merge(
        traffic_df,
        on=KEYS,
        how="inner",
        validate="one_to_one"
    ).reset_index(drop=True)

    if len(df) != len(motion_df):
        raise ValueError("Some movement sessions lack traffic data")

    if not (
        df["game_name"] == df["traffic_game_name"]
    ).all():
        raise ValueError("Movement/traffic game mismatch")

    if df["post_ssq_total"].isna().any():
        raise ValueError("Missing SSQ outcomes")

    all_features = set(
        f for features in FEATURE_SETS.values()
        for f in features
    )
    missing = all_features - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Numerical fields should not silently become categories.
    for feature in movement + traffic + user_numeric:
        df[feature] = pd.to_numeric(df[feature], errors="coerce")

    if df[traffic].isna().any().any():
        raise ValueError("Missing traffic measurements")

    df["high_risk"] = (
        df["post_ssq_total"] > 30
    ).astype(int)

    y = df["high_risk"].to_numpy()
    groups = df["participant_id"].to_numpy()
    folds = list(
        GroupKFold(n_splits=5).split(df, y, groups)
    )

    print("=== MULTIMODAL MODEL V1 ===")
    print("Sessions:", len(df))
    print("Participants:", df["participant_id"].nunique())
    print("High-risk:", int(y.sum()))
    print("Window:", WINDOW)

    predictions = df[
        KEYS + ["game_name", "post_ssq_total", "high_risk"]
    ].copy()

    rows = []

    for name, features in FEATURE_SETS.items():
        oof = np.full(len(df), np.nan)

        for train, test in folds:
            if len(np.unique(y[train])) < 2:
                raise ValueError("Single-class training fold")

            if name == "prevalence_baseline":
                oof[test] = float(np.mean(y[train]))
            else:
                model = make_model(features)
                model.fit(df.iloc[train][features], y[train])
                oof[test] = model.predict_proba(
                    df.iloc[test][features]
                )[:, 1]

        if not np.isfinite(oof).all():
            raise ValueError(f"Invalid predictions: {name}")

        # Fixed top-20% selection for descriptive comparison,
        # not an optimized operating threshold.
        n_selected = int(np.ceil(0.20 * len(df)))
        selected = np.zeros(len(df), dtype=int)
        selected[np.argsort(-oof)[:n_selected]] = 1

        result = {
            "model": name,
            "features": len(features),
            "roc_auc": roc_auc_score(y, oof),
            "pr_auc": average_precision_score(y, oof),
            "brier": brier_score_loss(y, oof),
            "precision_top20": precision_score(
                y, selected, zero_division=0
            ),
            "recall_top20": recall_score(
                y, selected, zero_division=0
            ),
        }

        rows.append(result)
        predictions[name] = oof

    results = pd.DataFrame(rows).sort_values(
        "pr_auc", ascending=False
    )

    print("\nMODEL COMPARISON:")
    print(results.round(4).to_string(index=False))

    results.to_csv(
        OUT / "questset_multimodal_v1_comparison.csv",
        index=False
    )
    predictions.to_csv(
        OUT / "questset_multimodal_v1_oof.csv",
        index=False
    )

    print("\nSaved comparison and OOF predictions.")
    print(
        "All model comparisons are exploratory. "
        "Selecting a final model requires nested evaluation."
    )


if __name__ == "__main__":
    main()
