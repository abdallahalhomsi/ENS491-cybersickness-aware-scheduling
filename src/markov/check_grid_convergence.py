
"""Numerical convergence of the fine-grid sickness model.

Compares multiple discretizations of the SAME continuous
stochastic burden model using identical Questset exposure.

Run:
    python3 -m src.markov.check_grid_convergence

This tests numerical discretization, not clinical validity.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .dynamics import Exposure, stimulus_rate
from .questset_exposure import PARAMS, WINDOW


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/markov"
SOURCE = OUT / "questset_m2_second_exposure.csv"

BIN_COUNTS = [150, 300, 600]
INITIAL_BURDEN = 1.0 / 6.0


def make_grid(n_bins):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


def step_distribution(distribution, edges, centers, motion):
    exposure = Exposure(
        motion=float(motion),
        optical_flow=0.0,
        delay=0.0,
        expiry=0.0,
    )

    accumulation = stimulus_rate(exposure, PARAMS)

    recovery = (
        PARAMS.recovery_base
        + PARAMS.recovery_state * centers
    )

    next_mean = centers + accumulation - recovery
    sigma = PARAMS.noise_sd

    if sigma <= 0:
        raise ValueError(
            "This convergence test requires positive noise_sd."
        )

    cdf = ndtr(
        (
            edges[None, 1:-1]
            - next_mean[:, None]
        ) / sigma
    )

    cumulative = np.concatenate(
        [
            np.zeros((len(centers), 1)),
            cdf,
            np.ones((len(centers), 1)),
        ],
        axis=1,
    )

    kernel = np.maximum(
        np.diff(cumulative, axis=1),
        0.0,
    )

    kernel /= kernel.sum(axis=1, keepdims=True)

    updated = distribution @ kernel
    updated /= updated.sum()

    return updated


def collapse(distribution, centers):
    return np.array([
        distribution[centers < 1 / 3].sum(),
        distribution[
            (centers >= 1 / 3)
            & (centers < 2 / 3)
        ].sum(),
        distribution[centers >= 2 / 3].sum(),
    ])


def simulate_grid(n_bins, motions):
    edges, centers = make_grid(n_bins)

    distribution = np.zeros(n_bins)

    initial_index = int(
        np.argmin(np.abs(centers - INITIAL_BURDEN))
    )
    distribution[initial_index] = 1.0

    rows = []

    for index, motion in enumerate(motions):
        distribution = step_distribution(
            distribution,
            edges,
            centers,
            motion,
        )

        if (index + 1) % 30 == 0:
            states = collapse(distribution, centers)

            rows.append({
                "bins": n_bins,
                "second": index + 1,
                "comfortable": states[0],
                "mild": states[1],
                "high": states[2],
                "mean_burden": float(
                    distribution @ centers
                ),
            })

    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    if not SOURCE.exists():
        raise FileNotFoundError(
            "Run questset_exposure.py first."
        )

    frame = pd.read_csv(SOURCE)

    if len(frame) != WINDOW:
        raise ValueError(
            f"Expected {WINDOW} one-second exposure records."
        )

    if not np.array_equal(
        frame["second"].to_numpy(),
        np.arange(1, WINDOW + 1),
    ):
        raise ValueError("Exposure seconds are not consecutive.")

    motions = frame[
        "normalized_motion_exposure"
    ].to_numpy(dtype=float)

    if not np.isfinite(motions).all():
        raise ValueError("Nonfinite motion exposure.")

    if np.any((motions < 0) | (motions > 1)):
        raise ValueError("Motion exposure outside [0,1].")

    results = []

    for n_bins in BIN_COUNTS:
        print(f"Simulating {n_bins} bins...", flush=True)
        results.append(simulate_grid(n_bins, motions))

    output = pd.concat(results, ignore_index=True)

    # Compare results with the finest available grid.
    reference = output.loc[
        output["bins"].eq(max(BIN_COUNTS))
    ].set_index("second")

    rows = []

    for n_bins in BIN_COUNTS:
        subset = output.loc[
            output["bins"].eq(n_bins)
        ].set_index("second")

        for second in subset.index:
            current = subset.loc[second]
            target = reference.loc[second]

            state_l1 = sum(
                abs(current[name] - target[name])
                for name in ["comfortable", "mild", "high"]
            )

            rows.append({
                "bins": n_bins,
                "second": second,
                "state_l1_vs_600": state_l1,
                "high_difference_vs_600":
                    current["high"] - target["high"],
                "mean_burden_difference_vs_600":
                    current["mean_burden"] - target["mean_burden"],
            })

    errors = pd.DataFrame(rows)

    output.to_csv(
        OUT / "grid_convergence_trajectories.csv",
        index=False,
    )

    errors.to_csv(
        OUT / "grid_convergence_errors.csv",
        index=False,
    )

    print("\n=== FINAL DISTRIBUTION BY GRID SIZE ===")

    final = output.loc[
        output.second.eq(WINDOW)
    ]

    print(
        final.round(6).to_string(index=False)
    )

    print("\n=== ERROR RELATIVE TO 600 BINS ===")

    final_errors = errors.loc[
        errors.second.eq(WINDOW)
    ]

    print(
        final_errors.round(8).to_string(index=False)
    )

    print("\nSaved:")
    print(" - grid_convergence_trajectories.csv")
    print(" - grid_convergence_errors.csv")

    print(" - grid_convergence_errors.csv")

    print("\nLimitations:")
    print(" - 600 bins is a numerical reference, not ground truth.")
    print(" - All model coefficients remain illustrative.")
    print(" - The test does not validate true sickness states.")


if __name__ == "__main__":
    main()
