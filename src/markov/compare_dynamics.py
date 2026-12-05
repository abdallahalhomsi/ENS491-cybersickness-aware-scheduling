
"""Compare candidate Markov sickness dynamics.

Research exploration only: parameters and simulated
outcomes are not empirically validated.

Run:
    python3 -m src.markov.compare_dynamics
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .dynamics import (
    Exposure,
    DynamicsParameters,
    stimulus_rate,
)
from .transitions import classify_burden


OUT = Path("results/markov")
N_RUNS = 200
DURATION = 180
SEED = 42

# Deliberately slower illustrative dynamics than
# the original transition-matrix demonstration.
# These values are NOT calibrated to Questset.
PARAMS = DynamicsParameters(
    motion_weight=0.003,
    flow_weight=0.003,
    delay_weight=0.002,
    expiry_weight=0.004,
    interaction_weight=0.002,
    recovery_base=0.004,
    recovery_state=0.002,
    noise_sd=0.012,
)


def exposure_at(second):
    if 60 <= second < 120:
        return Exposure(
            motion=1.0,
            optical_flow=1.0,
            delay=0.8,
            expiry=0.7,
        ), "poor"

    return Exposure(), "good"


def simulate(model_name, noise_sequence):
    burden = 0.25
    adaptation = 0.0
    records = []

    for second in range(DURATION):
        exposure, condition = exposure_at(second)

        stimulus = stimulus_rate(
            exposure, PARAMS
        )

        recovery = (
            PARAMS.recovery_base
            + PARAMS.recovery_state * burden
        )

        if model_name == "nonlinear":
            # Hypothesis: intense motion and network
            # impairment interact nonlinearly.
            stimulus += (
                0.003 * exposure.motion ** 2
                + 0.002
                * exposure.motion
                * exposure.expiry
            )

        elif model_name == "adaptive":
            # Hypothesis: adaptation builds during
            # exposure and decays afterward.
            intensity = (
                exposure.motion
                + exposure.optical_flow
            ) / 2.0

            adaptation += (
                intensity - adaptation
            ) / 45.0

            adaptation = float(
                np.clip(adaptation, 0, 1)
            )

            recovery += (
                0.003 * adaptation
            )

        elif model_name != "linear":
            raise ValueError(model_name)

        burden = float(
            np.clip(
                burden
                + stimulus
                - recovery
                + noise_sequence[second],
                0,
                1,
            )
        )

        records.append({
            "second": second + 1,
            "condition": condition,
            "burden": burden,
            "state": classify_burden(burden),
        })

    return pd.DataFrame(records)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    models = [
        "linear",
        "nonlinear",
        "adaptive",
    ]

    summaries = []
    trajectories = []

    for run in range(N_RUNS):
        # Common noise across models makes
        # their comparison more controlled.
        noise = rng.normal(
            0,
            PARAMS.noise_sd,
            DURATION,
        )

        for model in models:
            trajectory = simulate(
                model, noise
            )

            trajectories.append(
                trajectory.assign(
                    run=run,
                    model=model,
                )
            )

            summaries.append({
                "run": run,
                "model": model,
                "final_burden":
                    trajectory.burden.iloc[-1],
                "peak_burden":
                    trajectory.burden.max(),
                "mean_burden":
                    trajectory.burden.mean(),
                "high_state_seconds":
                    int((trajectory.state == 2).sum()),
                "burden_after_poor_exposure":
                    trajectory.burden.iloc[119],
            })

    summary = pd.DataFrame(summaries)
    all_trajectories = pd.concat(
        trajectories, ignore_index=True
    )

    aggregate = summary.groupby("model").agg(
        final_burden_mean=("final_burden", "mean"),
        peak_burden_mean=("peak_burden", "mean"),
        mean_burden=("mean_burden", "mean"),
        high_state_seconds_mean=(
            "high_state_seconds", "mean"
        ),
        burden_after_poor_exposure_mean=(
            "burden_after_poor_exposure", "mean"
        ),
    )

    print("\n=== MODEL COMPARISON ===")
    print(aggregate.round(4).to_string())

    phase = all_trajectories.copy()
    phase["phase"] = pd.cut(
        phase.second,
        bins=[0, 60, 120, 180],
        labels=[
            "initial_good",
            "poor",
            "recovery_good",
        ],
    )

    phase_summary = phase.groupby(
        ["model", "phase"],
        observed=True,
    ).burden.mean()

    print("\n=== MEAN BURDEN BY PHASE ===")
    print(phase_summary.round(4).to_string())

    summary.to_csv(
        OUT / "dynamics_model_runs.csv",
        index=False,
    )

    aggregate.to_csv(
        OUT / "dynamics_model_comparison.csv"
    )

    phase_summary.to_csv(
        OUT / "dynamics_phase_comparison.csv"
    )

    # Average trajectory per second and model.
    mean_trajectory = (
        all_trajectories
        .groupby(["model", "second"])
        .burden.mean()
        .reset_index()
    )

    mean_trajectory.to_csv(
        OUT / "dynamics_mean_trajectories.csv",
        index=False,
    )

    print("\nSaved four CSV files to:", OUT)
    print("All parameters are illustrative.")
    print("Results do not establish clinical validity.")


if __name__ == "__main__":
    main()
