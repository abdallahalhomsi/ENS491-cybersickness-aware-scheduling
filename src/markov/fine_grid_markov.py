
"""Fine-grid approximation of continuous hidden sickness burden.

Compares:
1. Direct 30-second, three-state matrices
2. Repeated 1-second, three-state matrices
3. A 101-bin continuous-burden approximation

The fine-grid method evolves a probability distribution over
burden values rather than resetting burden to three state centers.

Run:
    python3 -m src.markov.fine_grid_markov
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .dynamics import Exposure, stimulus_rate
from .transitions import transition_matrix
from .questset_exposure import PARAMS, WINDOW, BLOCK


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/markov"

N_BINS = 101

EDGES = np.linspace(0.0, 1.0, N_BINS + 1)
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2.0

INITIAL_BURDEN = 1.0 / 6.0


def exposure_from_motion(value):
    return Exposure(
        motion=float(value),
        optical_flow=0.0,
        delay=0.0,
        expiry=0.0,
    )


def fine_transition_matrix(exposure):
    """One-second transition kernel for the continuous burden model.

    Mean next burden:
        z + stimulus(exposure) - recovery(z)

    Gaussian process noise:
        standard deviation PARAMS.noise_sd

    Values outside [0,1] are clipped into the boundary bins.
    """

    stimulus = stimulus_rate(exposure, PARAMS)

    recovery = (
        PARAMS.recovery_base
        + PARAMS.recovery_state * CENTERS
    )

    next_mean = (
        CENTERS + stimulus - recovery
    )

    sigma = PARAMS.noise_sd

    if sigma < 0:
        raise ValueError("Negative noise standard deviation")

    if sigma == 0:
        kernel = np.zeros(
            (N_BINS, N_BINS),
            dtype=float,
        )

        destinations = np.searchsorted(
            EDGES,
            np.clip(next_mean, 0, 1),
            side="right",
        ) - 1

        destinations = np.clip(
            destinations, 0, N_BINS - 1
        )

        kernel[
            np.arange(N_BINS),
            destinations,
        ] = 1.0

        return kernel

    # Probability that the Gaussian next burden falls
    # below each interior bin boundary.
    interior_cdf = ndtr(
        (
            EDGES[None, 1:-1]
            - next_mean[:, None]
        ) / sigma
    )

    # First bin absorbs values below zero.
    # Final bin absorbs values above one.
    cumulative = np.concatenate(
        [
            np.zeros((N_BINS, 1)),
            interior_cdf,
            np.ones((N_BINS, 1)),
        ],
        axis=1,
    )

    kernel = np.diff(
        cumulative,
        axis=1,
    )

    kernel = np.maximum(kernel, 0.0)

    kernel /= kernel.sum(
        axis=1,
        keepdims=True,
    )

    if not np.allclose(
        kernel.sum(axis=1),
        1.0,
        atol=1e-10,
    ):
        raise AssertionError(
            "Fine-grid transition rows do not sum to one"
        )

    return kernel


def collapse_states(distribution):
    """Convert 101 burden bins into three sickness states."""

    result = np.array([
        distribution[CENTERS < 1 / 3].sum(),
        distribution[
            (CENTERS >= 1 / 3)
            & (CENTERS < 2 / 3)
        ].sum(),
        distribution[CENTERS >= 2 / 3].sum(),
    ])

    if not np.isclose(result.sum(), 1.0):
        raise AssertionError(
            "Collapsed state probabilities do not sum to one"
        )

    return result


def load_exposure():
    path = OUT / "questset_m2_second_exposure.csv"

    if not path.exists():
        raise FileNotFoundError(
            "Run questset_exposure.py first"
        )

    data = pd.read_csv(path)

    if len(data) != WINDOW:
        raise ValueError(
            f"Expected {WINDOW} one-second exposure values"
        )

    values = data[
        "normalized_motion_exposure"
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite exposure")

    if np.any((values < 0) | (values > 1)):
        raise ValueError("Exposure outside [0,1]")

    return data, values


def main():
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame, motions = load_exposure()

    # Method 1: direct 30-second three-state matrices.
    direct = np.array([1.0, 0.0, 0.0])

    # Method 2: repeated one-second three-state matrices.
    coarse = np.array([1.0, 0.0, 0.0])

    # Method 3: probability mass over 101 burden bins.
    fine = np.zeros(N_BINS)

    initial_index = np.argmin(
        np.abs(CENTERS - INITIAL_BURDEN)
    )

    fine[initial_index] = 1.0

    rows = []

    for second in range(WINDOW):
        exposure = exposure_from_motion(
            motions[second]
        )

        coarse_matrix = transition_matrix(
            exposure,
            PARAMS,
            dt=1.0,
        )

        fine_matrix = fine_transition_matrix(
            exposure
        )

        coarse = coarse @ coarse_matrix
        fine = fine @ fine_matrix

        if (second + 1) % BLOCK == 0:
            start = second + 1 - BLOCK

            section = frame.iloc[
                start:second + 1
            ]

            average_motion = float(
                np.average(
                    section["normalized_motion_exposure"],
                    weights=section["covered_duration_s"],
                )
            )

            direct_matrix = transition_matrix(
                exposure_from_motion(average_motion),
                PARAMS,
                dt=BLOCK,
            )

            direct = direct @ direct_matrix

            fine_three = collapse_states(fine)

            if not np.isclose(fine.sum(), 1.0):
                raise AssertionError(
                    "Fine distribution is not normalized"
                )

            rows.append({
                "second": second + 1,
                "mean_motion": average_motion,
                "direct_comfortable": direct[0],
                "direct_mild": direct[1],
                "direct_high": direct[2],
                "coarse_comfortable": coarse[0],
                "coarse_mild": coarse[1],
                "coarse_high": coarse[2],
                "fine_comfortable": fine_three[0],
                "fine_mild": fine_three[1],
                "fine_high": fine_three[2],
                "fine_mean_burden":
                    float(np.dot(fine, CENTERS)),
                "direct_vs_fine_l1":
                    float(np.abs(direct - fine_three).sum()),
                "coarse_vs_fine_l1":
                    float(np.abs(coarse - fine_three).sum()),
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUT / "fine_grid_comparison.csv",
        index=False,
    )

    # Save the full 101-bin final probability distribution.
    pd.DataFrame({
        "burden_center": CENTERS,
        "probability": fine,
    }).to_csv(
        OUT / "fine_grid_final_distribution.csv",
        index=False,
    )

    print("\n=== THREE APPROXIMATION METHODS ===")

    print(
        result[[
            "second",
            "direct_high",
            "coarse_high",
            "fine_high",
            "fine_mean_burden",
            "direct_vs_fine_l1",
            "coarse_vs_fine_l1",
        ]].round(6).to_string(index=False)
    )

    print("\n=== FINAL STATE DISTRIBUTIONS ===")

    final = result.iloc[-1]

    for name in ["direct", "coarse", "fine"]:
        probabilities = [
            final[f"{name}_comfortable"],
            final[f"{name}_mild"],
            final[f"{name}_high"],
        ]

        print(
            f"{name:>8}:",
            np.round(probabilities, 6),
        )

    print("\nSaved:")
    print(" - results/markov/fine_grid_comparison.csv")
    print(" - results/markov/fine_grid_final_distribution.csv")

    print("\nInterpretation:")
    print(
        "The 101-bin approximation preserves smaller "
        "changes in continuous burden."
    )
    print(
        "It is still a numerical approximation of an "
        "illustrative stochastic model."
    )
    print(
        "Numerical consistency does not establish "
        "physiological validity."
    )


if __name__ == "__main__":
    main()
