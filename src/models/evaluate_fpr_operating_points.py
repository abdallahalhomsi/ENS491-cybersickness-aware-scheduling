
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    confusion_matrix,
    fbeta_score,
)
from sklearn.model_selection import GroupKFold

from optimize_risk_thresholds import (
    ROOT, KEYS, TRAFFIC, MODELS, TARGETS, make_model
)

OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

FPR_LIMITS = [0.10, 0.20, 0.30]


def inner_oof_scores(X, y, groups, features):
    """Predictions generated without using validation participants."""
    scores = np.full(len(y), np.nan)

    cv = GroupKFold(n_splits=4)

    for train, validation in cv.split(X, y, groups):
        if len(np.unique(y[train])) < 2:
            raise ValueError("Single-class training fold")

        model = make_model(features)
        model.fit(X.iloc[train], y[train])

        scores[validation] = model.predict_proba(
            X.iloc[validation]
        )[:, 1]

    if not np.isfinite(scores).all():
        raise ValueError("Incomplete inner predictions")

    return scores


def choose_fpr_threshold(scores, y, max_fpr):
    """
    Choose the lowest threshold with empirical
    FPR <= max_fpr on the inner OOF predictions.

    The strict threshold above the boundary score
    handles ties conservatively.
    """
    negative_scores = np.sort(scores[y == 0])[::-1]

    if len(negative_scores) == 0:
        raise ValueError("No negative training examples")

    allowed_fp = int(np.floor(max_fpr * len(negative_scores)))

    if allowed_fp >= len(negative_scores):
        return 0.0

    boundary = negative_scores[allowed_fp]

    return float(np.nextafter(boundary, np.inf))


def main():
    movement = pd.read_csv(
        ROOT / "questset_second_generation_features.csv"
    )
    traffic = pd.read_csv(
        ROOT / "questset_full_traffic_features.csv"
    )

    movement = movement[movement.window == "1min"].copy()
    traffic = traffic[traffic.window == "1min"].copy()

    if movement.duplicated(KEYS).any():
        raise ValueError("Duplicate movement keys")

    if traffic.duplicated(KEYS).any():
        raise ValueError("Duplicate traffic keys")

    df = movement.merge(
        traffic[KEYS + TRAFFIC],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    ).reset_index(drop=True)

    if len(df) != len(movement) or len(df) != 120:
        raise ValueError("Unexpected number of matched sessions")

    groups = df["participant_id"].to_numpy()
    outer = list(
        GroupKFold(n_splits=5).split(df, groups=groups)
    )

    results = []
    decisions_rows = []

    for target, cutoff in TARGETS:
        y = (df[target] > cutoff).astype(int).to_numpy()

        print(f"\n=== {target} > {cutoff} ===")
        print(f"Positive sessions: {y.sum()}/{len(y)}")

        for name, features in MODELS.items():
            probabilities = np.full(len(y), np.nan)

            decisions = {
                limit: np.full(len(y), -1, dtype=int)
                for limit in FPR_LIMITS
            }

            fold_thresholds = {
                limit: [] for limit in FPR_LIMITS
            }

            for train, test in outer:
                X_train = df.iloc[train][features]
                y_train = y[train]
                g_train = groups[train]

                scores = inner_oof_scores(
                    X_train, y_train, g_train, features
                )

                final_model = make_model(features)
                final_model.fit(X_train, y_train)

                probabilities[test] = final_model.predict_proba(
                    df.iloc[test][features]
                )[:, 1]

                for limit in FPR_LIMITS:
                    threshold = choose_fpr_threshold(
                        scores, y_train, limit
                    )

                    fold_thresholds[limit].append(threshold)

                    decisions[limit][test] = (
                        probabilities[test] >= threshold
                    ).astype(int)

            if not np.isfinite(probabilities).all():
                raise ValueError("Missing probabilities")

            for limit in FPR_LIMITS:
                pred = decisions[limit]

                if (pred < 0).any():
                    raise ValueError("Missing decisions")

                tn, fp, fn, tp = confusion_matrix(
                    y, pred, labels=[0, 1]
                ).ravel()

                result = {
                    "target": target,
                    "ssq_cutoff": cutoff,
                    "model": name,
                    "training_fpr_limit": limit,
                    "observed_fpr": fp / (fp + tn),
                    "precision": precision_score(
                        y, pred, zero_division=0
                    ),
                    "recall": recall_score(
                        y, pred, zero_division=0
                    ),
                    "f2": fbeta_score(
                        y, pred, beta=2, zero_division=0
                    ),
                    "tp": int(tp),
                    "fp": int(fp),
                    "tn": int(tn),
                    "fn": int(fn),
                    "flagged": int(pred.sum()),
                    "mean_threshold": float(np.mean(
                        fold_thresholds[limit]
                    )),
                }

                results.append(result)

                print(
                    f"{name:19s} "
                    f"limit={limit:.0%} "
                    f"FPR={result['observed_fpr']:.3f} "
                    f"P={result['precision']:.3f} "
                    f"R={result['recall']:.3f} "
                    f"F2={result['f2']:.3f} "
                    f"TP={tp} FP={fp} FN={fn}"
                )

                for i in range(len(df)):
                    decisions_rows.append({
                        "participant_id": df.loc[
                            i, "participant_id"
                        ],
                        "session_number": df.loc[
                            i, "session_number"
                        ],
                        "target": target,
                        "ssq_cutoff": cutoff,
                        "model": name,
                        "training_fpr_limit": limit,
                        "actual": int(y[i]),
                        "probability": float(probabilities[i]),
                        "predicted": int(pred[i]),
                    })

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUT / "questset_fpr_operating_points.csv",
        index=False,
    )

    pd.DataFrame(decisions_rows).to_csv(
        OUT / "questset_fpr_operating_points_oof.csv",
        index=False,
    )

    print("\n=== FLAG-EVERYONE BASELINES ===")

    for target, cutoff in TARGETS:
        y = (df[target] > cutoff).astype(int).to_numpy()

        print(
            f"{target} > {cutoff}: "
            f"precision={y.mean():.3f}, "
            f"recall=1.000, FPR=1.000"
        )

    print("\nSaved results to results/tables/")
    print("FPR limits were selected on inner training folds.")
    print("Observed held-out FPR may exceed the limits.")


if __name__ == "__main__":
    main()
