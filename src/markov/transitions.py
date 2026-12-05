
"""Finite-state Markov transition probabilities."""

from math import erf, sqrt

import numpy as np

from .dynamics import (
    DynamicsParameters,
    Exposure,
    drift,
)


STATE_NAMES = (
    "Comfortable",
    "Mild",
    "High",
)

STATE_CENTERS = np.array([
    1 / 6,
    1 / 2,
    5 / 6,
])

STATE_EDGES = (
    1 / 3,
    2 / 3,
)


def classify_burden(burden: float) -> int:
    """Convert normalized burden into a discrete state."""

    if (
        not np.isfinite(burden)
        or not 0 <= burden <= 1
    ):
        raise ValueError(
            "Burden must be finite and between 0 and 1"
        )

    return int(
        np.searchsorted(
            STATE_EDGES,
            burden,
            side="right",
        )
    )


def _normal_cdf(
    x: float,
    mean: float,
    sd: float,
) -> float:

    return 0.5 * (
        1.0
        + erf(
            (x - mean)
            / (sd * sqrt(2.0))
        )
    )


def transition_matrix(
    exposure: Exposure,
    params: DynamicsParameters,
    dt: float = 1.0,
) -> np.ndarray:
    """
    Construct a 3x3 Markov transition matrix.

    Rows represent current states.
    Columns represent next states.

    Each row must sum to 1.

    Uses state-bin centers as an approximation.
    """

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive")

    sigma = (
        params.noise_sd
        * sqrt(dt)
    )

    rows = []

    for center in STATE_CENTERS:

        mean = (
            center
            + dt * drift(
                float(center),
                exposure,
                params,
            )
        )

        if sigma == 0:
            row = np.zeros(3)

            state = classify_burden(
                float(np.clip(mean, 0, 1))
            )

            row[state] = 1.0

        else:
            p0 = _normal_cdf(
                STATE_EDGES[0],
                mean,
                sigma,
            )

            p01 = _normal_cdf(
                STATE_EDGES[1],
                mean,
                sigma,
            )

            row = np.array([
                p0,
                p01 - p0,
                1.0 - p01,
            ])

            row = np.maximum(
                row, 0.0
            )

            row /= row.sum()

        rows.append(row)

    matrix = np.vstack(rows)

    if not np.isfinite(matrix).all():
        raise AssertionError(
            "Transition matrix contains invalid values"
        )

    if not np.allclose(
        matrix.sum(axis=1),
        1.0,
    ):
        raise AssertionError(
            "Transition matrix rows must sum to 1"
        )

    return matrix
