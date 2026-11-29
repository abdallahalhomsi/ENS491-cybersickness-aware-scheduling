
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

OUT = Path("results/tables")
RNG = np.random.default_rng(42)

FILES = [
    OUT / "questset_expanded_model_oof.csv",
    OUT / "questset_game_normalized_oof.csv",
]


def metrics(df):
    y = df["target"].to_numpy()
    pred = df["predicted"].to_numpy()

    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())

    return {
        "n": len(df),
        "positives": int(y.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision_score(
            y, pred, zero_division=0
        ),
        "recall": recall_score(
            y, pred, zero_division=0
        ),
        "specificity": (
            tn / (tn + fp)
            if tn + fp else np.nan
        ),
    }


def participant_bootstrap(df, repeats=2000):
    ids = df["participant_id"].unique()

    groups = {
        pid: group
        for pid, group in df.groupby("participant_id")
    }

    estimates = []

    for _ in range(repeats):
        sampled_ids = RNG.choice(
            ids, size=len(ids), replace=True
        )

        sampled = pd.concat(
            [groups[pid] for pid in sampled_ids],
            ignore_index=True,
        )

        estimates.append(metrics(sampled))

    estimates = pd.DataFrame(estimates)

    result = {}

    for column in [
        "precision", "recall", "specificity"
    ]:
        lo, hi = np.quantile(
            estimates[column].dropna(),
            [0.025, 0.975],
        )

        result[f"{column}_ci_low"] = lo
        result[f"{column}_ci_high"] = hi

    return result


def main():
    predictions = pd.concat(
        [pd.read_csv(path) for path in FILES],
        ignore_index=True,
    )

    if predictions.duplicated([
        "dataset", "model",
        "participant_id", "session_number"
    ]).any():
        raise ValueError("Duplicate prediction records")

    summary_rows = []
    game_rows = []
    fold_rows = []

    for (dataset, model), df in predictions.groupby(
        ["dataset", "model"]
    ):
        summary = metrics(df)

        if df["target"].nunique() == 2:
            summary["roc_auc"] = roc_auc_score(
                df["target"], df["score"]
            )

            summary["pr_auc"] = average_precision_score(
                df["target"], df["score"]
            )

        summary.update(
            participant_bootstrap(df)
        )

        summary.update({
            "dataset": dataset,
            "model": model,
        })

        summary_rows.append(summary)

        for game, group in df.groupby("game_name"):
            row = metrics(group)

            row.update({
                "dataset": dataset,
                "model": model,
                "game_name": game,
            })

            game_rows.append(row)

        for fold, group in df.groupby("fold"):
            row = metrics(group)

            row.update({
                "dataset": dataset,
                "model": model,
                "fold": fold,
            })

            fold_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    games = pd.DataFrame(game_rows)
    folds = pd.DataFrame(fold_rows)

    print("\n=== OVERALL ROBUSTNESS ===")
    print(
        summary.round(3).to_string(index=False)
    )

    print("\n=== EXPANDED: ERRORS BY GAME ===")

    selected = games[
        games.dataset == "expanded"
    ]

    print(
        selected[
            [
                "model", "game_name",
                "tp", "fp", "fn", "tn",
                "precision", "recall", "specificity"
            ]
        ].round(3).to_string(index=False)
    )

    print("\n=== EXPANDED: FOLD VARIABILITY ===")

    selected = folds[
        folds.dataset == "expanded"
    ]

    print(
        selected[
            [
                "model", "fold",
                "tp", "fp", "fn", "tn",
                "precision", "recall"
            ]
        ].round(3).to_string(index=False)
    )

    summary.to_csv(
        OUT / "questset_final_robustness_summary.csv",
        index=False,
    )

    games.to_csv(
        OUT / "questset_final_game_errors.csv",
        index=False,
    )

    folds.to_csv(
        OUT / "questset_final_fold_errors.csv",
        index=False,
    )

    print("\nSaved final audit tables.")
    print(
        "Bootstrap intervals resample participants "
        "from existing OOF predictions."
    )
    print(
        "They do not account for model selection "
        "or refitting uncertainty."
    )


if __name__ == "__main__":
    main()
