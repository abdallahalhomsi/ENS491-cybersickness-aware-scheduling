
"""ENS491: Three-State Network-Dependent Discomfort Markov Model.

States:
    0 = Comfortable
    1 = Mild discomfort
    2 = High discomfort

Rows represent CURRENT states.
Columns represent NEXT states.

IMPORTANT:
Transition probabilities and network thresholds are provisional
research assumptions, not clinically calibrated estimates.
"""

from __future__ import annotations

from typing import Sequence
import math

STATES = ("Comfortable", "Mild", "High")

MODEL_VERSION = "three_state_v0.1_provisional"

# -------------------------------------------------
# 1. Network-dependent transition matrices
# -------------------------------------------------

MATRICES = {

    "good": (
        (0.94, 0.06, 0.00),
        (0.18, 0.79, 0.03),
        (0.04, 0.21, 0.75),
    ),

    "moderate": (
        (0.86, 0.13, 0.01),
        (0.09, 0.80, 0.11),
        (0.02, 0.12, 0.86),
    ),

    "poor": (
        (0.72, 0.25, 0.03),
        (0.03, 0.70, 0.27),
        (0.01, 0.04, 0.95),
    ),
}


# -------------------------------------------------
# 2. Network classification thresholds
# -------------------------------------------------

GOOD_DELAY_MS = 20.0
GOOD_EXPIRY_RATIO = 0.02

MODERATE_DELAY_MS = 50.0
MODERATE_EXPIRY_RATIO = 0.08


# -------------------------------------------------
# 3. Validate transition probabilities
# -------------------------------------------------

def validate_matrix(
    matrix: Sequence[Sequence[float]],
    tol: float = 1e-12
) -> None:

    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("Transition matrix must be 3 x 3.")

    for row in matrix:

        if any(not (0 <= value <= 1) for value in row):
            raise ValueError(
                "Transition probabilities must be between 0 and 1."
            )

        if abs(sum(row) - 1.0) > tol:
            raise ValueError(
                "Each transition matrix row must sum to 1."
            )


# -------------------------------------------------
# 4. Classify current network conditions
# -------------------------------------------------

def classify_network(
    delay_ms: float,
    expiry_ratio: float
) -> str:

    if not math.isfinite(delay_ms) or delay_ms < 0:
        raise ValueError(
            "delay_ms must be finite and nonnegative."
        )

    if (
        not math.isfinite(expiry_ratio)
        or not 0 <= expiry_ratio <= 1
    ):
        raise ValueError(
            "expiry_ratio must be between 0 and 1."
        )

    if (
        delay_ms <= GOOD_DELAY_MS
        and expiry_ratio <= GOOD_EXPIRY_RATIO
    ):
        return "good"

    if (
        delay_ms <= MODERATE_DELAY_MS
        and expiry_ratio <= MODERATE_EXPIRY_RATIO
    ):
        return "moderate"

    return "poor"


# -------------------------------------------------
# 5. Select the appropriate transition matrix
# -------------------------------------------------

def transition_matrix(
    delay_ms: float,
    expiry_ratio: float
):

    condition = classify_network(
        delay_ms,
        expiry_ratio
    )

    return MATRICES[condition]


# -------------------------------------------------
# 6. Calculate next-state probabilities
# -------------------------------------------------

def predict_next(
    belief: Sequence[float],
    matrix: Sequence[Sequence[float]]
):

    if (
        len(belief) != 3
        or any(
            not math.isfinite(value) or value < 0
            for value in belief
        )
    ):
        raise ValueError(
            "Belief must contain three valid probabilities."
        )

    if abs(sum(belief) - 1.0) > 1e-10:
        raise ValueError(
            "Belief probabilities must sum to 1."
        )

    validate_matrix(matrix)

    next_belief = tuple(
        sum(
            belief[i] * matrix[i][j]
            for i in range(3)
        )
        for j in range(3)
    )

    return next_belief


# -------------------------------------------------
# 7. Complete prediction function
# -------------------------------------------------

def predict_from_telemetry(
    belief,
    delay_ms,
    expiry_ratio
):

    matrix = transition_matrix(
        delay_ms,
        expiry_ratio
    )

    return predict_next(
        belief,
        matrix
    )


# Validate all defined matrices when importing
for matrix in MATRICES.values():
    validate_matrix(matrix)


# -------------------------------------------------
# 8. Example execution
# -------------------------------------------------

if __name__ == "__main__":

    initial_belief = (0.20, 0.50, 0.30)

    users = [
        ("User 1", 15, 0.01),
        ("User 2", 35, 0.03),
        ("User 3", 60, 0.08),
    ]

    for user, delay, expiry in users:

        condition = classify_network(delay, expiry)

        prediction = predict_from_telemetry(
            initial_belief,
            delay,
            expiry
        )

        print(f"\n{user}")
        print(f"Network condition: {condition}")
        print(f"Comfortable: {prediction[0]:.4f}")
        print(f"Mild: {prediction[1]:.4f}")
        print(f"High: {prediction[2]:.4f}")
