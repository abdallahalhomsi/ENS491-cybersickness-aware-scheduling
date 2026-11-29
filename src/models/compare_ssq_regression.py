
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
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
USER = ["pre_ssq_total", "vr_experience", "gaming_experience"]
GAME = ["game_name", "game_speed"]

FEATURE_SETS = {
    "training_mean": [],
    "game_only": ["game_name"],
    "movement_only": MOVEMENT,
    "movement_context": MOVEMENT + USER + GAME,
    "full_multimodal": MOVEMENT + TRAFFIC + USER + GAME,
}

NUMERIC = set(MOVEMENT + TRAFFIC + ["pre_ssq_total"])


def make_model(features):
    numeric = [f for f in features if f in NUMERIC]
    categorical = [f for f in features if f not in NUMERIC]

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
        ("regressor", Ridge(alpha=10.0)),
    ])


def main():
    motion = pd.read_csv(
        ROOT / "questset_second_generation_features.csv"
    )
    traffic = pd.read_csv(
        ROOT / "questset_full_traffic_features.csv"
    )

    motion = motion[motion.window == "1min"].copy()
    traffic = traffic[traffic.window == "1min"].copy()

    if motion.duplicated(KEYS).any() or traffic.duplicated(KEYS).any():
        raise ValueError("Duplicate participant/session/window keys")

    df = motion.merge(
        traffic[KEYS + TRAFFIC],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    ).reset_index(drop=True)

    if len(df) != len(motion):
        raise ValueError("Movement and traffic sessions do not match")

    groups = df["participant_id"].to_numpy()
    folds = list(GroupKFold(n_splits=5).split(df, groups=groups))

    targets = ["post_ssq_total", "delta_ssq_total"]
    results = []

    predictions = df[
        KEYS + ["game_name", "pre_ssq_total"]
    ].copy()

    print("\n=== SSQ REGRESSION COMPARISON ===")
    print("Sessions:", len(df))
    print("Participants:", df.participant_id.nunique())

    for target in targets:
        y = df[target].to_numpy(dtype=float)

        if not np.isfinite(y).all():
            raise ValueError("Nonfinite values in " + target)

        predictions[target] = y

        print("\nTARGET:", target)

        for name, features in FEATURE_SETS.items():
            oof = np.full(len(df), np.nan)

            for train, test in folds:
                if name == "training_mean":
                    oof[test] = np.mean(y[train])
                else:
                    model = make_model(features)
                    model.fit(df.iloc[train][features], y[train])
                    oof[test] = model.predict(
                        df.iloc[test][features]
                    )

            if not np.isfinite(oof).all():
                raise ValueError("Invalid predictions: " + name)

            mae = mean_absolute_error(y, oof)
            rmse = np.sqrt(mean_squared_error(y, oof))

            results.append({
                "target": target,
                "model": name,
                "mae": mae,
                "rmse": rmse,
            })

            predictions[f"{target}_{name}"] = oof

            print(
                f"{name:22s} "
                f"MAE={mae:.3f} RMSE={rmse:.3f}"
            )

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUT / "questset_ssq_regression_comparison.csv",
        index=False,
    )

    predictions.to_csv(
        OUT / "questset_ssq_regression_oof.csv",
        index=False,
    )

    print("\nResults saved in results/tables/")
    print(
        "Exploratory evaluation; tuning or selecting a final "
        "model requires nested participant-grouped validation."
    )


if __name__ == "__main__":
    main()
