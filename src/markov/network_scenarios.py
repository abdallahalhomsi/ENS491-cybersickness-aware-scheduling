
"""Controlled network-conditioned Markov sickness scenarios.

Uses the SAME measured Questset motion in every scenario.
Only hypothetical network delay and expiry vary.

Network coefficients are illustrative, not calibrated.
A positive network effect is assumed by the equations,
not demonstrated by Questset observations.

Run:
    python3 -m src.markov.network_scenarios
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .dynamics import Exposure
from .interface import (
    advance_hidden_distribution,
    initial_distribution,
)
from .questset_exposure import PARAMS, WINDOW


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/markov"
SOURCE = OUT / "questset_m2_second_exposure.csv"

N_BINS = 300

# Provisional network-related coefficients.
# These must NOT be interpreted as fitted effects.
SCENARIO_PARAMS = replace(
    PARAMS,
    delay_weight=0.002,
    expiry_weight=0.004,
    interaction_weight=0.002,
)

SCENARIOS = {
    "no_impairment": (0.0, 0.0),
    "moderate_impairment": (0.4, 0.3),
    "severe_impairment": (0.8, 0.7),
}

IMPAIRMENT_START = 60
IMPAIRMENT_END = 120


def load_motion():
    data = pd.read_csv(SOURCE)

    if len(data) != WINDOW:
        raise ValueError(
            f"Expected {WINDOW} exposure records"
        )

    if not np.array_equal(
        data["second"].to_numpy(),
        np.arange(1, WINDOW + 1),
    ):
        raise ValueError(
            "Exposure records must cover seconds 1..180"
        )

    motion = data[
        "normalized_motion_exposure"
    ].to_numpy(dtype=float)

    if not np.isfinite(motion).all():
        raise ValueError("Nonfinite motion exposure")

    if np.any((motion < 0) | (motion > 1)):
        raise ValueError("Invalid motion exposure")

    return motion


def run_scenario(
    name,
    motion_values,
    delay,
    expiry,
    params,
):
    distribution = initial_distribution(
        initial_burden=1.0 / 6.0,
        n_bins=N_BINS,
    )

    records = []

    for index, motion in enumerate(motion_values):

        second_start = index

        # Simulated network impairment exists only
        # from 60 seconds to 120 seconds.
        impaired = (
            IMPAIRMENT_START
            <= second_start
            < IMPAIRMENT_END
        )

        actual_delay = delay if impaired else 0.0
        actual_expiry = expiry if impaired else 0.0

        exposure = Exposure(
            motion=float(motion),
            optical_flow=0.0,
            delay=float(actual_delay),
            expiry=float(actual_expiry),
        )

        result = advance_hidden_distribution(
            distribution,
            exposure,
            params,
            dt=1.0,
        )

        distribution = result.distribution

        probabilities = result.state_probabilities

        if not np.isclose(
            probabilities.sum(),
            1.0,
            atol=1e-9,
        ):
            raise AssertionError(
                "Invalid three-state probabilities"
            )

        records.append({
            "scenario": name,
            "second": index + 1,
            "motion_exposure": float(motion),
            "simulated_delay": actual_delay,
            "simulated_expiry": actual_expiry,
            "comfortable": probabilities[0],
            "mild": probabilities[1],
            "high": probabilities[2],
            "mean_burden": result.mean_burden,
        })

    return pd.DataFrame(records)


def main():
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    motion = load_motion()

    trajectories = []

    for name, (delay, expiry) in SCENARIOS.items():
        print(
            f"Running {name}...",
            flush=True,
        )

        trajectory = run_scenario(
            name,
            motion,
            delay,
            expiry,
            SCENARIO_PARAMS,
        )

        trajectories.append(trajectory)

    combined = pd.concat(
        trajectories,
        ignore_index=True,
    )

    # Negative control:
    # With network coefficients set to zero,
    # severe network inputs must have no effect.
    print(
        "Running zero-network-coefficient control...",
        flush=True,
    )

    control = run_scenario(
        "zero_coefficient_control",
        motion,
        0.8,
        0.7,
        PARAMS,
    )

    baseline = combined.loc[
        combined.scenario.eq("no_impairment")
    ].reset_index(drop=True)

    columns = [
        "comfortable",
        "mild",
        "high",
        "mean_burden",
    ]

    control_error = float(
        np.max(
            np.abs(
                baseline[columns].to_numpy()
                - control[columns].to_numpy()
            )
        )
    )

    if not np.allclose(
        baseline[columns],
        control[columns],
        atol=1e-10,
        rtol=0,
    ):
        raise AssertionError(
            "Network inputs changed outcomes even "
            "when all network coefficients were zero"
        )

    checkpoints = combined.loc[
        combined.second.isin(
            [30, 60, 90, 120, 150, 180]
        )
    ].copy()

    baseline_at_checkpoints = (
        checkpoints.loc[
            checkpoints.scenario.eq("no_impairment"),
            ["second", "mean_burden", "high"],
        ]
        .rename(
            columns={
                "mean_burden": "baseline_burden",
                "high": "baseline_high",
            }
        )
    )

    comparison = checkpoints.merge(
        baseline_at_checkpoints,
        on="second",
        how="left",
        validate="many_to_one",
    )

    comparison["burden_difference"] = (
        comparison.mean_burden
        - comparison.baseline_burden
    )

    comparison["high_probability_difference"] = (
        comparison.high
        - comparison.baseline_high
    )

    combined.to_csv(
        OUT / "network_scenario_trajectories.csv",
        index=False,
    )

    comparison.to_csv(
        OUT / "network_scenario_comparison.csv",
        index=False,
    )

    print("\n=== NETWORK SCENARIO COMPARISON ===")

    print(
        comparison[[
            "scenario",
            "second",
            "mean_burden",
            "high",
            "burden_difference",
            "high_probability_difference",
        ]]
        .round(5)
        .to_string(index=False)
    )

    print("\n=== FINAL RESULTS ===")

    print(
        combined.loc[
            combined.second.eq(WINDOW),
            [
                "scenario",
                "comfortable",
                "mild",
                "high",
                "mean_burden",
            ],
        ]
        .round(6)
        .to_string(index=False)
    )

    print(
        "\nZero-network-coefficient control error:",
        control_error,
    )

    print("\nSaved:")
    print(" - network_scenario_trajectories.csv")
    print(" - network_scenario_comparison.csv")

    print("\nScientific limitations:")
    print(" - Questset motion is measured.")
    print(" - Network impairments are simulated.")
    print(" - Network effects are assumed, not calibrated.")
    print(" - States are latent model outputs.")
    print(" - No scheduler or RAN estimator is evaluated.")


if __name__ == "__main__":
    main()
