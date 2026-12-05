
"""Sensitivity of RAN sickness prediction to unknown motion.

Compares three hypothetical motion priors under identical
simulated network impairment histories.

No Questset motion is loaded and no SSQ labels are used.

Run:
    python3 -m src.markov.motion_prior_sensitivity
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .interface import initial_distribution
from .ran_prediction import (
    predict_next,
    network_observation,
)
from .network_scenarios import (
    SCENARIOS,
    IMPAIRMENT_END,
)


OUT = Path("results/markov")
N_BINS = 300
DURATION = 180

MOTION_PRIORS = {
    "low_motion": (
        [0.05, 0.15, 0.25],
        [0.25, 0.50, 0.25],
    ),
    "medium_motion": (
        [0.15, 0.35, 0.55],
        [0.25, 0.50, 0.25],
    ),
    "high_motion": (
        [0.45, 0.65, 0.85],
        [0.25, 0.50, 0.25],
    ),
}


def run_prediction(
    scenario,
    delay,
    expiry,
    prior_name,
    levels,
    weights,
):
    distribution = initial_distribution(
        n_bins=N_BINS
    )

    records = []

    for second in range(DURATION):
        observation = network_observation(
            second, delay, expiry
        )

        prediction = predict_next(
            distribution,
            observation,
            motion_levels=levels,
            motion_weights=weights,
        )

        distribution = prediction["distribution"]

        probabilities = prediction[
            "state_probabilities"
        ]

        if not np.isclose(
            distribution.sum(),
            1.0,
            atol=1e-9,
        ):
            raise AssertionError(
                "Burden distribution is not normalized."
            )

        records.append({
            "scenario": scenario,
            "motion_prior": prior_name,
            "second": second + 1,
            "comfortable": probabilities[0],
            "mild": probabilities[1],
            "high": probabilities[2],
            "mean_burden":
                prediction["mean_burden"],
        })

    return pd.DataFrame(records)


def main():
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    trajectories = []

    for scenario, (delay, expiry) in SCENARIOS.items():
        for name, (levels, weights) in MOTION_PRIORS.items():

            print(
                f"Running {scenario} / {name}...",
                flush=True,
            )

            trajectory = run_prediction(
                scenario,
                delay,
                expiry,
                name,
                levels,
                weights,
            )

            trajectories.append(trajectory)

    output = pd.concat(
        trajectories,
        ignore_index=True,
    )

    final = output.loc[
        output.second.eq(DURATION)
    ].copy()

    ranges = (
        final.groupby("scenario")
        .agg(
            minimum_high=("high", "min"),
            maximum_high=("high", "max"),
            minimum_burden=("mean_burden", "min"),
            maximum_burden=("mean_burden", "max"),
        )
        .reset_index()
    )

    ranges["high_probability_range"] = (
        ranges.maximum_high
        - ranges.minimum_high
    )

    print("\n=== FINAL RAN PREDICTIONS BY MOTION PRIOR ===")

    print(
        final[[
            "scenario",
            "motion_prior",
            "comfortable",
            "mild",
            "high",
            "mean_burden",
        ]]
        .round(5)
        .to_string(index=False)
    )

    print("\n=== UNCERTAINTY FROM MOTION-PRIOR CHOICE ===")

    print(
        ranges.round(5).to_string(index=False)
    )

    # Sanity check: the medium prior must reproduce
    # the previous RAN prediction configuration.
    previous_path = (
        OUT / "ran_motion_blind_predictions.csv"
    )

    if previous_path.exists():
        previous = pd.read_csv(previous_path)

        expected = previous.loc[
            previous.second.eq(DURATION),
            ["scenario", "pred_high"],
        ]

        observed = final.loc[
            final.motion_prior.eq("medium_motion"),
            ["scenario", "high"],
        ]

        comparison = observed.merge(
            expected,
            on="scenario",
            validate="one_to_one",
        )

        maximum_error = float(
            np.max(
                np.abs(
                    comparison.high
                    - comparison.pred_high
                )
            )
        )

        print(
            "\nMedium-prior reproduction error:",
            maximum_error,
        )

        if not np.isclose(
            maximum_error, 0.0, atol=1e-10
        ):
            raise AssertionError(
                "Medium prior does not reproduce "
                "previous RAN predictions."
            )

    output.to_csv(
        OUT / "motion_prior_trajectories.csv",
        index=False,
    )

    final.to_csv(
        OUT / "motion_prior_final.csv",
        index=False,
    )

    ranges.to_csv(
        OUT / "motion_prior_uncertainty.csv",
        index=False,
    )

    print("\nSaved three CSV files.")

    print("\nInterpretation:")
    print(
        "These ranges describe sensitivity to three "
        "chosen priors, not statistical confidence intervals."
    )
    print(
        "Motion priors and network effects are hypothetical."
    )
    print(
        "No true sickness measurements were used."
    )


if __name__ == "__main__":
    main()
