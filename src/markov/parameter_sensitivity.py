
"""Sensitivity analysis for proposed Markov sickness dynamics.

Run:
    python3 -m src.markov.parameter_sensitivity

Synthetic scenarios only. Not fitted to Questset.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .dynamics import (
    DynamicsParameters,
    Exposure,
    stimulus_rate,
)

OUT = Path("results/markov")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
RUNS = 200
DURATION = 300
CHANGE = 0.20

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

PARAMETERS_TO_TEST = [
    "motion_weight",
    "flow_weight",
    "delay_weight",
    "expiry_weight",
    "interaction_weight",
    "recovery_base",
    "recovery_state",
    "noise_sd",
]

SCENARIOS = {
    "motion_only": Exposure(
        motion=1.0,
        optical_flow=1.0,
    ),
    "network_only": Exposure(
        delay=0.8,
        expiry=0.7,
    ),
    "combined": Exposure(
        motion=1.0,
        optical_flow=1.0,
        delay=0.8,
        expiry=0.7,
    ),
}

# Identical random draws across parameter variants.
RNG = np.random.default_rng(SEED)
COMMON_NOISE = RNG.normal(
    size=(RUNS, DURATION)
)


def simulate(params, active_exposure):
    """Vectorized trajectories with common random noise."""

    burden = np.full(RUNS, 0.25)
    trajectory = np.zeros((RUNS, DURATION))

    good = Exposure()

    for second in range(DURATION):
        # 0-60s: good
        # 60-180s: exposure
        # 180-300s: recovery
        exposure = (
            active_exposure
            if 60 <= second < 180
            else good
        )

        accumulation = stimulus_rate(
            exposure, params
        )

        recovery = (
            params.recovery_base
            + params.recovery_state * burden
        )

        noise = (
            params.noise_sd
            * COMMON_NOISE[:, second]
        )

        burden = np.clip(
            burden + accumulation - recovery + noise,
            0.0,
            1.0,
        )

        trajectory[:, second] = burden

    return {
        "final_burden":
            float(trajectory[:, -1].mean()),
        "peak_burden":
            float(trajectory.max(axis=1).mean()),
        "burden_after_exposure":
            float(trajectory[:, 179].mean()),
        "mean_burden":
            float(trajectory.mean()),
        "high_state_seconds":
            float((trajectory >= 2 / 3).sum(axis=1).mean()),
    }


def main():
    rows = []

    for scenario_name, exposure in SCENARIOS.items():

        baseline = simulate(PARAMS, exposure)

        rows.append({
            "scenario": scenario_name,
            "parameter": "baseline",
            "variation": "baseline",
            **baseline,
        })

        for name in PARAMETERS_TO_TEST:

            value = getattr(PARAMS, name)

            for label, factor in [
                ("minus_20pct", 1 - CHANGE),
                ("plus_20pct", 1 + CHANGE),
            ]:
                modified = replace(
                    PARAMS,
                    **{name: value * factor},
                )

                outcome = simulate(
                    modified, exposure
                )

                rows.append({
                    "scenario": scenario_name,
                    "parameter": name,
                    "variation": label,
                    **outcome,
                })

    results = pd.DataFrame(rows)

    results.to_csv(
        OUT / "parameter_sensitivity_all.csv",
        index=False,
    )

    summary = []

    for scenario in SCENARIOS:

        part = results[
            results.scenario == scenario
        ]

        baseline = part[
            part.variation == "baseline"
        ].iloc[0]

        for parameter in PARAMETERS_TO_TEST:

            plus = part[
                (part.parameter == parameter)
                & (part.variation == "plus_20pct")
            ].iloc[0]

            minus = part[
                (part.parameter == parameter)
                & (part.variation == "minus_20pct")
            ].iloc[0]

            summary.append({
                "scenario": scenario,
                "parameter": parameter,
                "baseline_peak": baseline.peak_burden,
                "peak_change_minus":
                    minus.peak_burden - baseline.peak_burden,
                "peak_change_plus":
                    plus.peak_burden - baseline.peak_burden,
                "final_change_plus":
                    plus.final_burden - baseline.final_burden,
                "high_seconds_change_plus":
                    plus.high_state_seconds
                    - baseline.high_state_seconds,
            })

    sensitivity = pd.DataFrame(summary)

    sensitivity["absolute_peak_effect"] = (
        sensitivity[
            ["peak_change_minus", "peak_change_plus"]
        ].abs().max(axis=1)
    )

    sensitivity = sensitivity.sort_values(
        ["scenario", "absolute_peak_effect"],
        ascending=[True, False],
    )

    sensitivity.to_csv(
        OUT / "parameter_sensitivity_summary.csv",
        index=False,
    )

    print("\n=== BASELINE OUTCOMES ===")
    print(
        results[
            results.variation == "baseline"
        ][[
            "scenario",
            "final_burden",
            "peak_burden",
            "high_state_seconds",
        ]].round(4).to_string(index=False)
    )

    print("\n=== PARAMETER SENSITIVITY ===")
    print(
        sensitivity[[
            "scenario",
            "parameter",
            "peak_change_plus",
            "final_change_plus",
            "high_seconds_change_plus",
        ]].round(4).to_string(index=False)
    )

    print("\nSaved two sensitivity CSV files.")
    print("All results are synthetic, not calibrated.")
    print(
        "Sensitivity does not establish empirical "
        "parameter identifiability."
    )


if __name__ == "__main__":
    main()
