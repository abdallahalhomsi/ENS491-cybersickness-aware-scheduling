
"""Questset M2 motion exposure and illustrative Markov transitions.

Reuses the existing sickness-tuned sensory-conflict model.

Important:
- Reads movement from extracted Questset files or Questset.zip.
- Uses the original 6 Hz, 100 Hz-grid M2 reconstruction.
- Handles actual recording timestamps, not assumed exact 0.01s steps.
- Checks that one-second bins reproduce the saved M2 integral.
- Constructs illustrative 30-second Markov transition matrices.

Run:
    python3 -m src.markov.questset_exposure

Optional session selection:
    python3 -m src.markov.questset_exposure \
        --participant-id group1_order1_user0 \
        --session-number 1
"""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.models import evaluate_svc_baseline as svc
from .dynamics import DynamicsParameters, Exposure
from .transitions import transition_matrix


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
RAW = ROOT / "data/raw/Questset"
OUT = ROOT / "results/markov"

ARCHIVE = Path.home() / "Desktop/Grad/Questset.zip"

KEY = ["participant_id", "session_number"]
WINDOW = 180
BLOCK = 30
BANDWIDTH_HZ = 6

# Demonstration parameters, not calibrated to sickness data.
PARAMS = DynamicsParameters(
    motion_weight=0.018,
    flow_weight=0.0,
    delay_weight=0.0,
    expiry_weight=0.0,
    interaction_weight=0.0,
    recovery_base=0.004,
    recovery_state=0.002,
    noise_sd=0.012,
)


def read_movement(folder, relative):
    """Read extracted Questset CSV or its ZIP member."""

    relative = str(relative).replace("\\", "/")
    path = RAW / folder / relative

    if path.is_file():
        print("\nLoading extracted movement CSV:")
        print(path)
        return pd.read_csv(
            path, usecols=svc.POSE
        )[svc.POSE]

    if not ARCHIVE.is_file():
        raise FileNotFoundError(
            f"Movement file unavailable: {path}\n"
            f"Questset archive unavailable: {ARCHIVE}"
        )

    member = f"Questset/{folder}/{relative}"

    print("\nLoading movement CSV from ZIP:")
    print(member)

    with ZipFile(ARCHIVE) as z:
        if member not in z.namelist():
            raise FileNotFoundError(
                f"Missing ZIP member: {member}"
            )

        with z.open(member) as stream:
            pose = pd.read_csv(
                stream, usecols=svc.POSE
            )[svc.POSE]

    return pose


def load_selected_session(
    participant_id=None,
    session_number=None,
):
    labels = pd.read_csv(
        DATA / "questset_sessions_with_ssq_kennedy.csv"
    )

    scores = pd.read_csv(
        ROOT
        / "results/svc_baseline/session_conflict_scores.csv"
    )

    scores = scores.loc[
        scores["window_s"].eq(WINDOW),
        KEY + ["accumulated"],
    ].copy()

    if scores.empty:
        raise ValueError("No saved 180-second M2 scores")

    if scores.duplicated(KEY).any():
        raise ValueError("Duplicate M2 session keys")

    if labels.duplicated(KEY).any():
        raise ValueError("Duplicate Kennedy session keys")

    metadata = labels[
        KEY + [
            "cohort",
            "movement_filepath",
            "pre_ssq_total",
            "post_ssq_total",
        ]
    ]

    candidates = scores.merge(
        metadata,
        on=KEY,
        how="inner",
        validate="one_to_one",
    )

    if participant_id is not None:
        candidates = candidates.loc[
            candidates.participant_id.eq(participant_id)
        ]

    if session_number is not None:
        candidates = candidates.loc[
            candidates.session_number.eq(session_number)
        ]

    if candidates.empty:
        raise ValueError(
            "No matching eligible three-minute session"
        )

    selected = candidates.sort_values(KEY).iloc[0]

    folder = (
        "Complete data"
        if selected["cohort"] == "complete"
        else "Incomplete data"
    )

    pose = read_movement(
        folder, selected["movement_filepath"]
    )

    pose = pose.loc[
        pose["time"].between(0, WINDOW)
    ]

    raw = pose.to_numpy(dtype=float)

    if len(raw) < 3:
        raise ValueError("Insufficient pose samples")

    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite pose samples")

    time = raw[:, 0]
    position = raw[:, 1:4]
    quaternion = raw[:, 4:]

    if np.any(np.diff(time) <= 0):
        raise ValueError("Timestamps not strictly increasing")

    if np.any(
        np.linalg.norm(quaternion, axis=1) == 0
    ):
        raise ValueError("Invalid zero quaternion")

    return selected, time, position, quaternion


def calculate_conflict(time, position, quaternion):
    """Use the original M2 preprocessing and RK4 model."""

    gif, omega, gravity, dt, _ = svc.pose_inputs(
        time,
        position,
        quaternion,
        WINDOW,
        BANDWIDTH_HZ,
    )

    conflict, _ = svc.simulate(
        gif[:, None, :],
        omega[:, None, :],
        gravity[None, :],
        np.asarray([dt]),
        "sickness",
    )

    magnitude = np.linalg.norm(
        conflict[:, 0, :],
        axis=1,
    )

    if len(magnitude) != WINDOW * 100 + 1:
        raise ValueError(
            "Unexpected reconstructed sample count"
        )

    if not np.isfinite(magnitude).all():
        raise ValueError(
            "Nonfinite M2 conflict magnitude"
        )

    # The original pose_inputs() function uses:
    #
    # np.linspace(time[0], time[-1], 18001)
    #
    # Therefore, its actual step is not necessarily
    # exactly 0.01 seconds.
    grid = np.linspace(
        float(time[0]),
        float(time[-1]),
        len(magnitude),
    )

    actual_dt = float(grid[1] - grid[0])

    if not np.isclose(actual_dt, dt):
        raise AssertionError(
            "Reconstructed time grid does not match dt"
        )

    return grid, magnitude, dt


def aggregate_one_second(grid, magnitude):
    """Integrate conflict using actual timestamps.

    Build a cumulative trapezoidal integral, evaluate it
    at second boundaries, and take adjacent differences.

    This preserves the original total M2 integral even
    when sample timestamps are not exactly 0.01s apart.
    """

    intervals = np.diff(grid)

    if np.any(intervals <= 0):
        raise ValueError("Invalid reconstructed time grid")

    if not np.isfinite(magnitude).all():
        raise ValueError("Nonfinite conflict measurements")

    areas = (
        0.5
        * (magnitude[:-1] + magnitude[1:])
        * intervals
    )

    cumulative = np.concatenate([
        np.array([0.0]),
        np.cumsum(areas),
    ])

    original_total = float(cumulative[-1])

    # Second boundaries: 0, 1, 2, ..., 180.
    boundaries = np.arange(
        WINDOW + 1, dtype=float
    )

    # The original recording may start slightly after 0
    # or finish slightly before 180 seconds.
    # Do not invent measurements outside that range.
    clipped_boundaries = np.clip(
        boundaries,
        grid[0],
        grid[-1],
    )

    cumulative_at_boundaries = np.interp(
        clipped_boundaries,
        grid,
        cumulative,
    )

    conflict_integrals = np.diff(
        cumulative_at_boundaries
    )

    covered_duration = np.diff(
        clipped_boundaries
    )

    # Near-zero negative values can arise from
    # floating-point subtraction.
    conflict_integrals = np.maximum(
        conflict_integrals, 0.0
    )

    mean_conflict = np.divide(
        conflict_integrals,
        covered_duration,
        out=np.zeros_like(conflict_integrals),
        where=covered_duration > 0,
    )

    # Fixed illustrative normalization.
    # Scale has units m/s^2.
    scale = 1.0

    normalized = (
        mean_conflict
        / (mean_conflict + scale)
    )

    reconstructed_total = float(
        conflict_integrals.sum()
    )

    if not np.isclose(
        reconstructed_total,
        original_total,
        rtol=1e-10,
        atol=1e-8,
    ):
        raise AssertionError(
            "One-second aggregation did not preserve "
            "the original sensory-conflict integral"
        )

    frame = pd.DataFrame({
        "second": np.arange(1, WINDOW + 1),
        "covered_duration_s": covered_duration,
        "conflict_mean_m_s2": mean_conflict,
        "conflict_integral_m_s": conflict_integrals,
        "normalized_motion_exposure": normalized,
    })

    return frame, original_total


def make_markov_matrices(exposure_frame):
    """Produce illustrative 30-second transition matrices."""

    # Assumed initial Comfortable state.
    belief = np.array([1.0, 0.0, 0.0])

    rows = []

    for start in range(0, WINDOW, BLOCK):
        section = exposure_frame.iloc[
            start:start + BLOCK
        ]

        # Time-weighted average to account for
        # partial coverage at recording boundaries.
        durations = section[
            "covered_duration_s"
        ].to_numpy()

        motions = section[
            "normalized_motion_exposure"
        ].to_numpy()

        if durations.sum() <= 0:
            raise ValueError(
                "No recorded exposure in this block"
            )

        average_motion = float(
            np.average(
                motions,
                weights=durations,
            )
        )

        exposure = Exposure(
            motion=average_motion,
            optical_flow=0.0,
            delay=0.0,
            expiry=0.0,
        )

        matrix = transition_matrix(
            exposure,
            PARAMS,
            dt=BLOCK,
        )

        if matrix.shape != (3, 3):
            raise AssertionError("Expected 3x3 matrix")

        if not np.isfinite(matrix).all():
            raise AssertionError(
                "Nonfinite transition probabilities"
            )

        if np.any(matrix < -1e-12):
            raise AssertionError(
                "Negative transition probability"
            )

        if not np.allclose(
            matrix.sum(axis=1),
            1.0,
            atol=1e-10,
        ):
            raise AssertionError(
                "Transition rows do not sum to one"
            )

        belief = belief @ matrix

        if not np.isclose(
            belief.sum(),
            1.0,
            atol=1e-10,
        ):
            raise AssertionError(
                "Invalid probability distribution"
            )

        row = {
            "block_start_s": start,
            "block_end_s": start + BLOCK,
            "mean_normalized_motion": average_motion,
        }

        for i in range(3):
            for j in range(3):
                row[f"P_{i}_{j}"] = float(
                    matrix[i, j]
                )

        for i, name in enumerate([
            "comfortable",
            "mild",
            "high",
        ]):
            row[f"prob_{name}"] = float(
                belief[i]
            )

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--participant-id",
        default=None,
    )

    parser.add_argument(
        "--session-number",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected, time, pos, quat = (
        load_selected_session(
            args.participant_id,
            args.session_number,
        )
    )

    print("\n=== SELECTED QUESTSET SESSION ===")

    print(
        "Participant:",
        selected["participant_id"]
    )
    print(
        "Session:",
        int(selected["session_number"])
    )
    print(
        "Cohort:",
        selected["cohort"]
    )
    print(
        "Kennedy pre-SSQ:",
        selected["pre_ssq_total"]
    )
    print(
        "Kennedy post-SSQ:",
        selected["post_ssq_total"]
    )

    grid, magnitude, dt = calculate_conflict(
        time, pos, quat
    )

    print("\n=== TIMESTAMP DIAGNOSTICS ===")
    print("First recorded time:", grid[0])
    print("Last recorded time:", grid[-1])
    print("Actual reconstruction dt:", dt)
    print("Reconstruction samples:", len(grid))

    seconds, original_total = aggregate_one_second(
        grid, magnitude
    )

    reconstructed_integral = float(
        seconds["conflict_integral_m_s"].sum()
    )

    reference_integral = float(
        selected["accumulated"]
    )

    difference = abs(
        reconstructed_integral
        - reference_integral
    )

    print("\n=== M2 NUMERICAL VALIDATION ===")
    print(
        "Saved baseline M2:",
        round(reference_integral, 8)
    )
    print(
        "Original reconstructed integral:",
        round(original_total, 8)
    )
    print(
        "One-second-binned integral:",
        round(reconstructed_integral, 8)
    )
    print(
        "Absolute difference:",
        difference
    )

    if not np.isclose(
        reconstructed_integral,
        reference_integral,
        rtol=1e-7,
        atol=1e-6,
    ):
        raise AssertionError(
            "M2 reconstruction differs from saved "
            "baseline. Inspect the selected trace and "
            "original preprocessing before proceeding."
        )

    print("M2 validation: PASSED")

    matrices = make_markov_matrices(
        seconds
    )

    seconds.to_csv(
        OUT / "questset_m2_second_exposure.csv",
        index=False,
    )

    matrices.to_csv(
        OUT / "questset_motion_transition_matrices.csv",
        index=False,
    )

    print(
        "\n=== MOTION-CONDITIONED MARKOV MODEL ==="
    )

    columns = [
        "block_start_s",
        "block_end_s",
        "mean_normalized_motion",
        "prob_comfortable",
        "prob_mild",
        "prob_high",
    ]

    print(
        matrices[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nSaved:")
    print(" - questset_m2_second_exposure.csv")
    print(" - questset_motion_transition_matrices.csv")

    print("\nScientific limitations:")
    print(" - Motion is measured; sickness states are not.")
    print(" - Model coefficients are illustrative.")
    print(" - Initial state is assumed Comfortable.")
    print(" - Network impairment is set to zero.")
    print(" - These are not RAN-side belief estimates.")


if __name__ == "__main__":
    main()
