
"""Analyze held-out Kennedy SSQ endpoint prediction errors.

Run:
    python3 -m src.markov.diagnose_endpoint
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/markov")
SOURCE = OUT / "endpoint_feasibility_oof.csv"

KEY = ["participant_id", "session_number", "window"]
RNG = np.random.default_rng(42)


def main():
    data = pd.read_csv(SOURCE)

    required_models = {
        "pre_ssq_game",
        "pre_ssq_game_motion",
    }

    if not required_models.issubset(set(data.model)):
        raise ValueError("Expected model predictions missing")

    if data.duplicated(KEY + ["model"]).any():
        raise ValueError("Duplicate prediction keys")

    baseline = data[
        data.model == "pre_ssq_game"
    ].copy()

    movement = data[
        data.model == "pre_ssq_game_motion"
    ][KEY + ["predicted_delta"]].copy()

    combined = baseline.merge(
        movement,
        on=KEY,
        how="inner",
        validate="one_to_one",
        suffixes=("_baseline", "_movement"),
    )

    if len(combined) != len(baseline):
        raise ValueError("Unmatched model predictions")

    target = combined["kennedy_delta"]

    combined["error_baseline"] = (
        target - combined.predicted_delta_baseline
    ).abs()

    combined["error_movement"] = (
        target - combined.predicted_delta_movement
    ).abs()

    # Positive: adding movement made prediction worse.
    # Negative: adding movement helped.
    combined["error_difference"] = (
        combined.error_movement
        - combined.error_baseline
    )

    print("\n=== RESULTS BY GAME AND WINDOW ===")

    summary = (
        combined.groupby(["window", "game_name"])
        .agg(
            sessions=("participant_id", "size"),
            baseline_mae=("error_baseline", "mean"),
            movement_mae=("error_movement", "mean"),
            mean_difference=("error_difference", "mean"),
            movement_helped_sessions=(
                "error_difference",
                lambda s: int((s < 0).sum()),
            ),
        )
        .reset_index()
    )

    print(summary.round(3).to_string(index=False))

    print("\n=== PARTICIPANT BOOTSTRAP ===")

    bootstrap_rows = []

    for window, subset in combined.groupby("window"):
        participant_groups = {
            pid: group
            for pid, group in subset.groupby("participant_id")
        }

        ids = np.array(list(participant_groups))
        samples = []

        for _ in range(2000):
            sampled_ids = RNG.choice(
                ids, size=len(ids), replace=True
            )

            differences = np.concatenate([
                participant_groups[pid][
                    "error_difference"
                ].to_numpy()
                for pid in sampled_ids
            ])

            samples.append(differences.mean())

        low, high = np.percentile(
            samples, [2.5, 97.5]
        )

        bootstrap_rows.append({
            "window": window,
            "mean_mae_difference":
                subset.error_difference.mean(),
            "ci_low": low,
            "ci_high": high,
        })

    bootstrap = pd.DataFrame(bootstrap_rows)

    print(bootstrap.round(4).to_string(index=False))

    print("\n=== WORST MOVEMENT-RELATED ERRORS ===")

    worst = (
        combined[
            combined.window == "3min"
        ]
        .sort_values(
            "error_difference", ascending=False
        )
        .head(12)
    )

    print(
        worst[[
            "participant_id",
            "game_name",
            "cohort",
            "kennedy_delta",
            "error_baseline",
            "error_movement",
            "error_difference",
        ]].round(3).to_string(index=False)
    )

    summary.to_csv(
        OUT / "endpoint_errors_by_game.csv",
        index=False,
    )

    bootstrap.to_csv(
        OUT / "endpoint_paired_bootstrap.csv",
        index=False,
    )

    worst.to_csv(
        OUT / "endpoint_worst_movement_errors.csv",
        index=False,
    )

    print("\nSaved three diagnostic CSV files.")
    print(
        "Bootstrap intervals describe the existing "
        "OOF errors, not independent external validation."
    )


if __name__ == "__main__":
    main()
