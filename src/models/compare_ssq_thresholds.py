
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold

from compare_multimodal_models import make_model

ROOT = Path("data/processed")
OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["participant_id", "session_number", "window"]

TRAFFIC = [
    "packet_rate_total",
    "bitrate_mbps_dl",
    "packet_size_std",
    "packet_rate_1s_std",
    "interarrival_std",
]

MOTION = ["1min_acceleration_3d_std"]
CONTEXT = [
    "pre_ssq_total",
    "vr_experience",
    "gaming_experience",
    "game_name",
    "game_speed",
]

MODELS = {
    "game_only": ["game_name"],
    "movement_only": MOTION,
    "movement_context": MOTION + CONTEXT,
    "full_multimodal": MOTION + TRAFFIC + CONTEXT,
}

TARGETS = [
    ("post_ssq_total", 20),
    ("post_ssq_total", 30),
    ("delta_ssq_total", 20),
    ("delta_ssq_total", 30),
]


def main():
    motion = pd.read_csv(
        ROOT / "questset_second_generation_features.csv"
    )
    traffic = pd.read_csv(
        ROOT / "questset_full_traffic_features.csv"
    )

    motion = motion[motion.window == "1min"].copy()
    traffic = traffic[traffic.window == "1min"].copy()

    assert not motion.duplicated(KEYS).any()
    assert not traffic.duplicated(KEYS).any()

    df = motion.merge(
        traffic[KEYS + TRAFFIC],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    ).reset_index(drop=True)

    assert len(df) == 120

    groups = df["participant_id"].to_numpy()
    folds = list(
        GroupKFold(n_splits=5).split(df, groups=groups)
    )

    results = []
    prediction_rows = []

    for target, threshold in TARGETS:
        if df[target].isna().any():
            raise ValueError(f"Missing values in {target}")

        y = (df[target] > threshold).astype(int).to_numpy()

        print(
            f"\n=== {target} > {threshold} ==="
        )
        print(
            f"Positive: {y.sum()}/{len(y)} "
            f"({y.mean():.1%})"
        )

        for name, features in MODELS.items():
            oof = np.full(len(df), np.nan)

            for train, test in folds:
                if len(np.unique(y[train])) < 2:
                    raise ValueError(
                        "Single-class training fold"
                    )

                model = make_model(features)
                model.fit(
                    df.iloc[train][features],
                    y[train],
                )
                oof[test] = model.predict_proba(
                    df.iloc[test][features]
                )[:, 1]

            if not np.isfinite(oof).all():
                raise ValueError("Invalid predictions")

            # Fixed top-20% selection for descriptive
            # comparison, not a tuned probability threshold.
            selected = np.zeros(len(y), dtype=int)
            n = int(np.ceil(len(y) * 0.20))
            selected[np.argsort(-oof)[:n]] = 1

            result = {
                "target": target,
                "ssq_threshold": threshold,
                "model": name,
                "positives": int(y.sum()),
                "prevalence": float(y.mean()),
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
            results.append(result)

            print(
                f"{name:20s} "
                f"ROC={result['roc_auc']:.3f} "
                f"PR={result['pr_auc']:.3f} "
                f"Brier={result['brier']:.3f}"
            )

            for i in range(len(df)):
                prediction_rows.append({
                    "participant_id": df.loc[i, "participant_id"],
                    "session_number": df.loc[i, "session_number"],
                    "target": target,
                    "ssq_threshold": threshold,
                    "model": name,
                    "actual": int(y[i]),
                    "probability": float(oof[i]),
                })

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUT / "questset_threshold_sensitivity.csv",
        index=False,
    )
    pd.DataFrame(prediction_rows).to_csv(
        OUT / "questset_threshold_sensitivity_oof.csv",
        index=False,
    )

    print("\n=== FINAL COMPARISON ===")
    print(
        summary[[
            "target", "ssq_threshold", "model",
            "roc_auc", "pr_auc", "brier",
            "precision_top20", "recall_top20"
        ]].round(4).to_string(index=False)
    )

    print("\nSaved both result files.")
    print("Exploratory comparisons; no final model selected.")


if __name__ == "__main__":
    main()
