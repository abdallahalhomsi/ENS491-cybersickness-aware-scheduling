
"""Structural checks for Markov stimulus parameters.

Run:
    python3 -m src.markov.check_identifiability

Uses synthetic exposure inputs. Does not calibrate Questset.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from .dynamics import DynamicsParameters, Exposure, stimulus_rate

OUT = Path("results/markov")
OUT.mkdir(parents=True, exist_ok=True)

PARAMETERS = [
    "motion_weight",
    "flow_weight",
    "delay_weight",
    "expiry_weight",
    "interaction_weight",
]


def design_matrix(exposures):
    """Linear design for the proposed stimulus equation."""
    return np.array([
        [
            x.motion,
            x.optical_flow,
            x.delay,
            x.expiry,
            x.motion * x.expiry,
        ]
        for x in exposures
    ], dtype=float)


def diagnose(name, exposures, params):
    X = design_matrix(exposures)

    coefficients = np.array([
        getattr(params, name)
        for name in PARAMETERS
    ])

    y = np.array([
        stimulus_rate(x, params)
        for x in exposures
    ])

    singular = np.linalg.svd(
        X, compute_uv=False
    )

    rank = int(np.linalg.matrix_rank(X))

    estimated, _, _, _ = np.linalg.lstsq(
        X, y, rcond=None
    )

    prediction = X @ estimated

    print(f"\n=== {name.upper()} ===")
    print("Observations:", len(X))
    print("Independent columns:", rank, "/ 5")
    print("Singular values:", np.round(singular, 8))
    print(
        "Maximum reconstruction error:",
        float(np.max(np.abs(y - prediction)))
    )

    for parameter, actual, fitted in zip(
        PARAMETERS, coefficients, estimated
    ):
        print(
            f"{parameter:21s}"
            f" true={actual:.6f}"
            f" fitted={fitted:.6f}"
        )

    identifiable = rank == len(PARAMETERS)

    print(
        "Unique coefficient solution possible:",
        identifiable
    )

    return {
        "scenario": name,
        "observations": len(X),
        "rank": rank,
        "parameters": len(PARAMETERS),
        "full_column_rank": identifiable,
        "smallest_singular_value":
            float(singular[-1]),
        "maximum_reconstruction_error":
            float(np.max(np.abs(y - prediction))),
    }


def current_scenarios():
    """Inputs resembling our existing sensitivity experiment."""
    result = []

    for _ in range(60):
        result.append(Exposure())

    for _ in range(120):
        result.append(
            Exposure(motion=1, optical_flow=1)
        )

    for _ in range(120):
        result.append(
            Exposure(delay=0.8, expiry=0.7)
        )

    for _ in range(120):
        result.append(
            Exposure(
                motion=1,
                optical_flow=1,
                delay=0.8,
                expiry=0.7,
            )
        )

    return result


def independent_scenarios():
    """Synthetic experimental design with independent inputs."""
    rng = np.random.default_rng(42)

    return [
        Exposure(
            motion=float(row[0]),
            optical_flow=float(row[1]),
            delay=float(row[2]),
            expiry=float(row[3]),
        )
        for row in rng.uniform(
            0, 1, size=(500, 4)
        )
    ]


def motion_only_observations():
    """Illustration of limited observability, not real Questset data."""
    rng = np.random.default_rng(123)

    return [
        Exposure(motion=float(v))
        for v in rng.uniform(0, 1, 500)
    ]


def main():
    params = DynamicsParameters(
        motion_weight=0.003,
        flow_weight=0.003,
        delay_weight=0.002,
        expiry_weight=0.004,
        interaction_weight=0.002,
        recovery_base=0.004,
        recovery_state=0.002,
        noise_sd=0.012,
    )

    experiments = {
        "current_exposure_design": current_scenarios(),
        "independent_synthetic_design": independent_scenarios(),
        "motion_only_observable": motion_only_observations(),
    }

    rows = []

    for name, exposures in experiments.items():
        rows.append(
            diagnose(name, exposures, params)
        )

    pd.DataFrame(rows).to_csv(
        OUT / "stimulus_identifiability_audit.csv",
        index=False
    )

    print("\nSaved identifiability audit.")
    print(
        "Full rank is necessary but not sufficient "
        "for reliable empirical calibration."
    )
    print(
        "Stimulus rates here are generated from known "
        "coefficients, not observed sickness outcomes."
    )


if __name__ == "__main__":
    main()
