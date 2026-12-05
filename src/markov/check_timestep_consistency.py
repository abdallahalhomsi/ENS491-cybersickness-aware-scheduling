
"""Compare direct 30-second Markov matrices with 1-second composition.

Run:
    python3 -m src.markov.check_timestep_consistency

All transition probabilities remain illustrative.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .dynamics import Exposure
from .transitions import transition_matrix
from .questset_exposure import PARAMS, BLOCK, WINDOW


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/markov"
SOURCE = OUT / "questset_m2_second_exposure.csv"


def check_matrix(matrix, name):
    if matrix.shape != (3, 3):
        raise AssertionError(f"{name}: expected 3x3")

    if not np.isfinite(matrix).all():
        raise AssertionError(f"{name}: nonfinite values")

    if np.any(matrix < -1e-12):
        raise AssertionError(f"{name}: negative probabilities")

    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-10):
        raise AssertionError(f"{name}: rows do not sum to 1")


def exposure_from_motion(value):
    return Exposure(
        motion=float(value),
        optical_flow=0.0,
        delay=0.0,
        expiry=0.0,
    )


def main():
    frame = pd.read_csv(SOURCE)

    required = {
        "second",
        "covered_duration_s",
        "normalized_motion_exposure",
    }

    if not required.issubset(frame.columns):
        raise ValueError("Missing exposure columns")

    if len(frame) != WINDOW:
        raise ValueError(f"Expected {WINDOW} one-second rows")

    if not np.array_equal(
        frame["second"].to_numpy(),
        np.arange(1, WINDOW + 1),
    ):
        raise ValueError("Unexpected or unordered seconds")

    if not frame["normalized_motion_exposure"].between(0, 1).all():
        raise ValueError("Exposure outside [0,1]")

    prior_direct = np.array([1.0, 0.0, 0.0])
    prior_composed = prior_direct.copy()

    rows = []

    for start in range(0, WINDOW, BLOCK):
        section = frame.iloc[start:start + BLOCK]

        # This reproduces the previous experiment's
        # 30-second mean exposure approximation.
        average_motion = np.average(
            section["normalized_motion_exposure"],
            weights=section["covered_duration_s"],
        )

        direct = transition_matrix(
            exposure_from_motion(average_motion),
            PARAMS,
            dt=BLOCK,
        )

        # Compose the actual sequence of one-second
        # exposure-conditioned Markov matrices.
        composed = np.eye(3)

        for motion in section["normalized_motion_exposure"]:
            one_second = transition_matrix(
                exposure_from_motion(motion),
                PARAMS,
                dt=1.0,
            )
            check_matrix(one_second, "one-second")

            composed = composed @ one_second

        check_matrix(direct, "direct 30-second")
        check_matrix(composed, "composed 30-second")

        prior_direct = prior_direct @ direct
        prior_composed = prior_composed @ composed

        rows.append({
            "block_start_s": start,
            "block_end_s": start + BLOCK,
            "mean_motion": average_motion,
            "max_matrix_difference":
                np.max(np.abs(direct - composed)),
            "direct_prob_comfortable": prior_direct[0],
            "direct_prob_mild": prior_direct[1],
            "direct_prob_high": prior_direct[2],
            "composed_prob_comfortable": prior_composed[0],
            "composed_prob_mild": prior_composed[1],
            "composed_prob_high": prior_composed[2],
            "belief_l1_difference":
                np.abs(prior_direct - prior_composed).sum(),
        })

    result = pd.DataFrame(rows)

    OUT.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        OUT / "timestep_consistency.csv",
        index=False,
    )

    print("\n=== TRANSITION TIMESTEP CONSISTENCY ===")
    print(
        result[[
            "block_end_s",
            "max_matrix_difference",
            "direct_prob_high",
            "composed_prob_high",
            "belief_l1_difference",
        ]].round(6).to_string(index=False)
    )

    print("\n=== FINAL STATE DISTRIBUTIONS ===")
    print(
        "Direct 30-second:",
        np.round(prior_direct, 6),
    )
    print(
        "Composed 1-second:",
        np.round(prior_composed, 6),
    )

    print("\nSaved results/markov/timestep_consistency.csv")
    print(
        "Differences reflect alternative numerical "
        "approximations, not measured physiological effects."
    )


if __name__ == "__main__":
    main()
