
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
)

ROOT = Path("results/tables")
DATA = Path("data/processed")
KEYS = ["participant_id", "session_number"]

ROOT.mkdir(parents=True, exist_ok=True)


def require_unique(df, label):
    if df.duplicated(KEYS).any():
        raise ValueError(f"Duplicate session keys: {label}")


def load_models():
    # 3-minute conventional models
    windows = pd.read_csv(
        ROOT / "questset_window_comparison_oof.csv"
    )
    windows = windows[windows["window"] == "3min"]

    predictions = []

    for name in ["full_multimodal", "advanced_movement"]:
        part = windows[windows["model"] == name].copy()
        if len(part) != 120:
            raise ValueError(
                f"Expected 120 predictions for {name}, "
                f"found {len(part)}. Available: "
                f"{windows['model'].unique().tolist()}"
            )

        require_unique(part, name)

        part = part[KEYS + ["actual", "probability"]]
        part = part.rename(
            columns={"probability": name}
        )
        predictions.append(part)

    # CNN results use different grouped folds.
    cnn = pd.read_csv(
        ROOT / "questset_temporal_cnn_ablation_oof.csv"
    )
    cnn = cnn[cnn["configuration"] == "all_channels"]
    require_unique(cnn, "cnn_all_channels")

    if len(cnn) != 120:
        raise ValueError("Expected 120 CNN predictions")

    cnn = cnn[
        KEYS + ["actual", "probability"]
    ].rename(columns={
        "probability": "cnn_all_channels"
    })
    predictions.append(cnn)

    result = predictions[0]

    for part in predictions[1:]:
        result = result.merge(
            part,
            on=KEYS,
            how="inner",
            validate="one_to_one",
            suffixes=("", "_check"),
        )

        if not (
            result["actual"] ==
            result["actual_check"]
        ).all():
            raise ValueError("Label mismatch between models")

        result = result.drop(
            columns="actual_check"
        )

    return result


def high_recall_diagnostic(y, scores):
    """
    Threshold selected using pooled held-out labels.
    For error analysis only, not a valid deployment
    operating point.
    """
    p, r, thresholds = precision_recall_curve(y, scores)

    eligible = [
        i for i in range(len(thresholds))
        if r[i] >= 0.90
    ]

    if not eligible:
        return np.nan

    best = max(
        eligible,
        key=lambda i: (p[i], r[i])
    )
    return float(thresholds[best])


def main():
    models = load_models()

    labels = pd.read_csv(
        DATA / "questset_sessions_with_ssq.csv"
    )
    require_unique(labels, "SSQ labels")

    needed = [
        "pre_ssq_total",
        "post_ssq_total",
        "delta_ssq_total",
        "game_name",
    ]
    missing = set(needed) - set(labels.columns)
    if missing:
        raise ValueError(f"Missing metadata columns: {missing}")

    data = models.merge(
        labels[KEYS + needed],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )

    if len(data) != 120:
        raise ValueError("Expected 120 joined sessions")

    actual = (
        data["post_ssq_total"] > 30
    ).astype(int)

    if not (actual.to_numpy() == data["actual"].to_numpy()).all():
        raise ValueError("SSQ target mismatch")

    model_names = [
        "full_multimodal",
        "advanced_movement",
        "cnn_all_channels",
    ]

    print("=== FALSE-POSITIVE INVESTIGATION ===")
    print("Sessions:", len(data))
    print("High-risk:", int(actual.sum()))
    print("Negative:", int((1 - actual).sum()))

    summary = []
    game_tables = []

    for name in model_names:
        scores = data[name].to_numpy(dtype=float)

        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite scores: {name}")

        # Fixed screening capacity: 24 of 120 sessions.
        rank = np.argsort(-scores, kind="stable")
        selected = np.zeros(len(data), dtype=bool)
        selected[rank[:24]] = True

        data[f"{name}_top20"] = selected

        # High-recall diagnostic: optimistic threshold.
        threshold = high_recall_diagnostic(
            actual.to_numpy(), scores
        )

        diagnostic = scores >= threshold
        data[f"{name}_highrecall"] = diagnostic

        print(f"\n=== {name.upper()} ===")
        print("ROC-AUC:", round(
            roc_auc_score(actual, scores), 4
        ))
        print("PR-AUC:", round(
            average_precision_score(actual, scores), 4
        ))

        for mode, flag in [
            ("top20", selected),
            ("highrecall_diagnostic", diagnostic),
        ]:
            tp = int((flag & (actual == 1)).sum())
            fp = int((flag & (actual == 0)).sum())
            fn = int((~flag & (actual == 1)).sum())
            tn = int((~flag & (actual == 0)).sum())

            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)

            summary.append({
                "model": name,
                "mode": mode,
                "threshold": (
                    threshold
                    if mode == "highrecall_diagnostic"
                    else np.nan
                ),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": precision,
                "recall": recall,
            })

            print(
                f"{mode}: TP={tp} FP={fp} "
                f"FN={fn} TN={tn} "
                f"precision={precision:.3f} "
                f"recall={recall:.3f}"
            )

        # Analyze the false positives at the
        # exploratory high-recall threshold.
        fp_mask = diagnostic & (actual == 0)

        fp = data.loc[fp_mask].copy()
        fp["ssq_distance_from_30"] = (
            30 - fp["post_ssq_total"]
        )

        print("\nFalse positives by game:")
        counts = (
            fp.groupby("game_name")
            .size()
            .sort_values(ascending=False)
        )
        print(counts.to_string() if len(counts) else "None")

        print("\nFalse-positive SSQ distribution:")
        if len(fp):
            print(
                fp["post_ssq_total"]
                .describe()
                .round(2)
                .to_string()
            )

        print(
            "False positives with 20 < post-SSQ <= 30:",
            int(
                (
                    (fp["post_ssq_total"] > 20)
                    & (fp["post_ssq_total"] <= 30)
                ).sum()
            ),
        )

        # Game-level counts, including denominators.
        for game, group in data.groupby("game_name"):
            idx = group.index
            y_game = actual.loc[idx]
            predictions = diagnostic[idx]

            game_tables.append({
                "model": name,
                "game": game,
                "sessions": len(group),
                "actual_positives": int(y_game.sum()),
                "actual_negatives": int((y_game == 0).sum()),
                "false_positives": int(
                    (predictions & (y_game == 0)).sum()
                ),
                "true_positives": int(
                    (predictions & (y_game == 1)).sum()
                ),
            })

    # Identify sessions flagged by several models.
    highrecall_cols = [
        f"{name}_highrecall"
        for name in model_names
    ]

    data["models_flagging_highrisk"] = (
        data[highrecall_cols].sum(axis=1)
    )

    common_fp = data[
        (actual == 0)
        & (data["models_flagging_highrisk"] >= 2)
    ].copy()

    print("\n=== COMMON FALSE POSITIVES ===")
    print(
        "Negative sessions flagged by >=2 models:",
        len(common_fp)
    )

    view_cols = KEYS + [
        "game_name",
        "pre_ssq_total",
        "post_ssq_total",
        "delta_ssq_total",
        "models_flagging_highrisk",
    ]

    print(
        common_fp.sort_values(
            "models_flagging_highrisk",
            ascending=False,
        )[view_cols].head(20).to_string(index=False)
    )

    # Record the exploratory predictions and all SSQ
    # values so individual errors can be inspected.
    data.to_csv(
        ROOT / "questset_false_positive_session_audit.csv",
        index=False,
    )

    pd.DataFrame(summary).to_csv(
        ROOT / "questset_false_positive_summary.csv",
        index=False,
    )

    pd.DataFrame(game_tables).to_csv(
        ROOT / "questset_false_positive_by_game.csv",
        index=False,
    )

    print("\n=== SAVED FILES ===")
    print("questset_false_positive_session_audit.csv")
    print("questset_false_positive_summary.csv")
    print("questset_false_positive_by_game.csv")

    print(
        "\nCAUTION: highrecall_diagnostic thresholds "
        "were selected using pooled OOF labels."
    )
    print(
        "CNN and conventional models also used "
        "different grouped folds."
    )
    print(
        "Use these outputs to identify error patterns, "
        "not to claim validated high-recall performance."
    )


if __name__ == "__main__":
    main()
