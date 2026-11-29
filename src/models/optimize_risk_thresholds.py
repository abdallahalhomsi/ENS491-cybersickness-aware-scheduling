
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score, recall_score, fbeta_score,
    confusion_matrix, average_precision_score,
    roc_auc_score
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
    "interarrival_std"
]

MOTION = ["1min_acceleration_3d_std"]

CONTEXT = [
    "pre_ssq_total",
    "vr_experience",
    "gaming_experience",
    "game_name",
    "game_speed"
]

MODELS = {
    "game_only": ["game_name"],
    "movement_only": MOTION,
    "movement_context": MOTION + CONTEXT,
    "full_multimodal": MOTION + TRAFFIC + CONTEXT
}

TARGETS = [
    ("post_ssq_total", 30),
    ("delta_ssq_total", 20)
]

THRESHOLDS = np.arange(0.10, 0.91, 0.05)


def choose_threshold(X, y, groups, features):
    cv = GroupKFold(n_splits=4)
    scores = np.full(len(y), np.nan)

    for tr, val in cv.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            raise ValueError("Single-class inner training fold")

        model = make_model(features)
        model.fit(X.iloc[tr], y[tr])
        scores[val] = model.predict_proba(
            X.iloc[val]
        )[:, 1]

    if not np.isfinite(scores).all():
        raise ValueError("Incomplete inner predictions")

    values = [
        fbeta_score(
            y, scores >= t, beta=2, zero_division=0
        )
        for t in THRESHOLDS
    ]

    return float(THRESHOLDS[np.argmax(values)])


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
        raise ValueError("Duplicate session keys")

    df = motion.merge(
        traffic[KEYS + TRAFFIC],
        on=KEYS,
        how="inner",
        validate="one_to_one"
    ).reset_index(drop=True)

    if len(df) != 120:
        raise ValueError("Unexpected cohort size")

    groups = df["participant_id"].to_numpy()
    outer = list(
        GroupKFold(n_splits=5).split(df, groups=groups)
    )

    results = []
    predictions = []

    for target, cutoff in TARGETS:
        y = (df[target] > cutoff).astype(int).to_numpy()

        print(f"\n=== {target} > {cutoff} ===")
        print("Positives:", int(y.sum()))

        for name, features in MODELS.items():
            probabilities = np.full(len(y), np.nan)
            decisions = np.full(len(y), -1, dtype=int)
            chosen_thresholds = []

            for train, test in outer:
                X_train = df.iloc[train][features]
                y_train = y[train]
                g_train = groups[train]

                threshold = choose_threshold(
                    X_train, y_train, g_train, features
                )
                chosen_thresholds.append(threshold)

                model = make_model(features)
                model.fit(X_train, y_train)

                probabilities[test] = model.predict_proba(
                    df.iloc[test][features]
                )[:, 1]

                decisions[test] = (
                    probabilities[test] >= threshold
                ).astype(int)

            if not np.isfinite(probabilities).all():
                raise ValueError("Missing predictions")

            if np.any(decisions < 0):
                raise ValueError("Missing decisions")

            tn, fp, fn, tp = confusion_matrix(
                y, decisions, labels=[0, 1]
            ).ravel()

            result = {
                "target": target,
                "ssq_threshold": cutoff,
                "model": name,
                "precision": precision_score(
                    y, decisions, zero_division=0
                ),
                "recall": recall_score(
                    y, decisions, zero_division=0
                ),
                "f2": fbeta_score(
                    y, decisions, beta=2, zero_division=0
                ),
                "roc_auc": roc_auc_score(y, probabilities),
                "pr_auc": average_precision_score(
                    y, probabilities
                ),
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "mean_selected_threshold": np.mean(
                    chosen_thresholds
                ),
            }
            results.append(result)

            print(
                f"{name:20s} "
                f"P={result['precision']:.3f} "
                f"R={result['recall']:.3f} "
                f"F2={result['f2']:.3f} "
                f"TP={tp} FP={fp} FN={fn}"
            )

            for i in range(len(df)):
                predictions.append({
                    "participant_id": df.loc[i, "participant_id"],
                    "session_number": df.loc[i, "session_number"],
                    "target": target,
                    "ssq_threshold": cutoff,
                    "model": name,
                    "actual": int(y[i]),
                    "probability": probabilities[i],
                    "predicted": int(decisions[i])
                })

    summary = pd.DataFrame(results)
    summary.to_csv(
        OUT / "questset_nested_threshold_comparison.csv",
        index=False
    )
    pd.DataFrame(predictions).to_csv(
        OUT / "questset_nested_threshold_oof.csv",
        index=False
    )

    print("\nSaved nested threshold comparison.")


if __name__ == "__main__":
    main()
