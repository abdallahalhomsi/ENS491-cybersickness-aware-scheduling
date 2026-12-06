
"""Motion-blind RAN-side Markov prediction.

The RAN observes normalized network impairment but NOT
the user's actual headset motion or sickness state.

Unknown motion is marginalized using a hypothetical,
fixed motion prior.

This is prediction only:
- No sickness measurement is assumed.
- No Bayesian observation correction is performed.
- Motion prior and sickness coefficients are uncalibrated.

Run:
    python3 -m src.markov.ran_prediction
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dynamics import Exposure
from .interface import (
    initial_distribution,
    advance_hidden_distribution,
    collapse_to_three_states,
    burden_grid,
)
from .public_parameters import SCENARIO_PARAMS


OUT = Path("results/markov")
N_BINS = 300

# Illustrative distribution of unobserved motion.
# These values are NOT estimated from Questset.
MOTION_LEVELS = (0.15, 0.35, 0.55)
MOTION_WEIGHTS = (0.25, 0.50, 0.25)


@dataclass(frozen=True)
class RANObservation:
    """Only network-observable scenario inputs."""

    delay: float
    expiry: float

    def __post_init__(self):
        for value in (self.delay, self.expiry):
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    "Normalized network inputs must be in [0,1]"
                )


def predict_next(
    distribution,
    observation,
    motion_levels=MOTION_LEVELS,
    motion_weights=MOTION_WEIGHTS,
):
    """Predict sickness under uncertainty about motion.

    Applies the fine-grid transition for each candidate
    motion level and averages the resulting distributions.

    This is an explicitly assumed motion model, not a
    calibrated observation or inference model.
    """

    levels = np.asarray(motion_levels, dtype=float)
    weights = np.asarray(motion_weights, dtype=float)

    if levels.ndim != 1 or len(levels) == 0:
        raise ValueError("Invalid motion levels")

    if weights.shape != levels.shape:
        raise ValueError("Motion weights mismatch")

    if not np.isfinite(levels).all():
        raise ValueError("Nonfinite motion levels")

    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite motion weights")

    if np.any((levels < 0) | (levels > 1)):
        raise ValueError("Motion levels must be in [0,1]")

    if np.any(weights < 0) or not np.isclose(
        weights.sum(), 1.0
    ):
        raise ValueError(
            "Motion probabilities must be nonnegative and sum to 1"
        )

    updated = np.zeros_like(
        np.asarray(distribution, dtype=float)
    )

    for motion, weight in zip(levels, weights):
        exposure = Exposure(
            motion=float(motion),
            optical_flow=0.0,
            delay=observation.delay,
            expiry=observation.expiry,
        )

        result = advance_hidden_distribution(
            distribution,
            exposure,
            SCENARIO_PARAMS,
            dt=1.0,
        )

        updated += weight * result.distribution

    updated /= updated.sum()

    _, centers = burden_grid(len(updated))

    return {
        "distribution": updated,
        "state_probabilities":
            collapse_to_three_states(updated),
        "mean_burden": float(updated @ centers),
    }


def network_observation(second, delay, expiry):
    """Return scenario telemetry for the offline demonstration."""
    from .network_scenarios import IMPAIRMENT_END, IMPAIRMENT_START

    impaired = (
        IMPAIRMENT_START <= second < IMPAIRMENT_END
    )

    return RANObservation(
        delay=delay if impaired else 0.0,
        expiry=expiry if impaired else 0.0,
    )


def run_scenario(name, delay, expiry):
    import pandas as pd

    from .questset_exposure import WINDOW

    distribution = initial_distribution(
        n_bins=N_BINS
    )

    records = []

    for second in range(WINDOW):
        observation = network_observation(
            second, delay, expiry
        )

        result = predict_next(
            distribution,
            observation,
        )

        distribution = result["distribution"]
        probabilities = result["state_probabilities"]

        records.append({
            "scenario": name,
            "second": second + 1,
            "observed_delay": observation.delay,
            "observed_expiry": observation.expiry,
            "pred_comfortable": probabilities[0],
            "pred_mild": probabilities[1],
            "pred_high": probabilities[2],
            "pred_mean_burden": result["mean_burden"],
        })

    return pd.DataFrame(records)


def main():
    import pandas as pd

    from .network_scenarios import SCENARIOS
    from .questset_exposure import WINDOW

    OUT.mkdir(parents=True, exist_ok=True)

    results = []

    for name, (delay, expiry) in SCENARIOS.items():
        print(f"Predicting {name}...", flush=True)
        results.append(
            run_scenario(name, delay, expiry)
        )

    prediction = pd.concat(
        results, ignore_index=True
    )

    prediction.to_csv(
        OUT / "ran_motion_blind_predictions.csv",
        index=False,
    )

    # Comparison against a privileged simulator output.
    # This is NOT performance against true sickness labels.
    privileged = pd.read_csv(
        OUT / "network_scenario_trajectories.csv"
    )

    comparison = prediction.merge(
        privileged[
            ["scenario", "second", "high", "mean_burden"]
        ],
        on=["scenario", "second"],
        how="inner",
        validate="one_to_one",
    )

    if len(comparison) != len(prediction):
        raise ValueError(
            "Privileged simulator trajectories are incomplete"
        )

    comparison["high_difference"] = (
        comparison["pred_high"] - comparison["high"]
    )

    comparison["burden_difference"] = (
        comparison["pred_mean_burden"]
        - comparison["mean_burden"]
    )

    comparison.to_csv(
        OUT / "ran_vs_privileged_simulator.csv",
        index=False,
    )

    print("\n=== FINAL RAN-SIDE PREDICTIONS ===")

    final = comparison.loc[
        comparison.second.eq(WINDOW)
    ]

    print(
        final[[
            "scenario",
            "pred_comfortable",
            "pred_mild",
            "pred_high",
            "high",
            "high_difference",
        ]].round(5).to_string(index=False)
    )

    print("\nSaved:")
    print(" - ran_motion_blind_predictions.csv")
    print(" - ran_vs_privileged_simulator.csv")

    print("\nImportant:")
    print(" - RAN prediction did not access Questset motion.")
    print(" - Motion prior is hypothetical and fixed.")
    print(" - No sickness observation update occurred.")
    print(" - Privileged simulator output is not ground truth.")
    print(" - No scheduler has been evaluated.")


if __name__ == "__main__":
    main()
