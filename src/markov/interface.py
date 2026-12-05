
"""Shared fine-grid Markov sickness dynamics interface.

This module describes a hypothetical hidden sickness process.
It is NOT an empirical RAN belief estimator.

Default internal resolution: 300 bins.
External output: Comfortable / Mild / High probabilities.

The model parameters require calibration or scenario assumptions.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from .dynamics import (
    DynamicsParameters,
    Exposure,
    stimulus_rate,
)


DEFAULT_BINS = 300
STATE_NAMES = ("Comfortable", "Mild", "High")


@dataclass
class MarkovResult:
    distribution: np.ndarray
    state_probabilities: np.ndarray
    mean_burden: float


def burden_grid(n_bins=DEFAULT_BINS):
    """Return burden bin edges and centers."""

    if (
        not isinstance(n_bins, int)
        or n_bins < 3
        or n_bins % 3 != 0
    ):
        raise ValueError(
            "n_bins must be a positive multiple "
            "of three, at least 3"
        )

    edges = np.linspace(
        0.0, 1.0, n_bins + 1
    )

    centers = (
        edges[:-1] + edges[1:]
    ) / 2.0

    return edges, centers


def initial_distribution(
    initial_burden=1.0 / 6.0,
    n_bins=DEFAULT_BINS,
):
    """Initialize a point mass near a given burden."""

    if not np.isfinite(initial_burden):
        raise ValueError(
            "Initial burden must be finite"
        )

    if not 0 <= initial_burden <= 1:
        raise ValueError(
            "Initial burden must be in [0, 1]"
        )

    _, centers = burden_grid(n_bins)

    distribution = np.zeros(n_bins)

    index = int(
        np.argmin(
            np.abs(centers - initial_burden)
        )
    )

    distribution[index] = 1.0

    return distribution


def validate_distribution(
    distribution,
    n_bins,
):
    """Verify a valid hidden-burden distribution."""

    distribution = np.asarray(
        distribution, dtype=float
    )

    if distribution.shape != (n_bins,):
        raise ValueError(
            f"Expected distribution shape ({n_bins},)"
        )

    if not np.isfinite(distribution).all():
        raise ValueError(
            "Distribution contains nonfinite values"
        )

    if np.any(distribution < 0):
        raise ValueError(
            "Distribution contains negative values"
        )

    if not np.isclose(
        distribution.sum(),
        1.0,
        atol=1e-9,
    ):
        raise ValueError(
            "Distribution must sum to 1"
        )

    return distribution


def transition_kernel(
    exposure,
    params,
    dt=1.0,
    n_bins=DEFAULT_BINS,
):
    """Create a fine-grid transition kernel.

    Continuous burden update:

      z_next = clip(
          z + dt * (stimulus - recovery)
          + sqrt(dt) * Gaussian(0, noise_sd),
          0, 1
      )

    Each row represents a starting burden bin.
    Each column represents a destination bin.
    """

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(
            "dt must be finite and positive"
        )

    edges, centers = burden_grid(n_bins)

    accumulation = stimulus_rate(
        exposure, params
    )

    recovery = (
        params.recovery_base
        + params.recovery_state * centers
    )

    next_mean = (
        centers
        + dt * (accumulation - recovery)
    )

    sigma = (
        params.noise_sd * np.sqrt(dt)
    )

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(
            "Invalid noise standard deviation"
        )

    if sigma == 0:
        destinations = np.searchsorted(
            edges,
            np.clip(next_mean, 0, 1),
            side="right",
        ) - 1

        destinations = np.clip(
            destinations, 0, n_bins - 1
        )

        kernel = np.zeros(
            (n_bins, n_bins)
        )

        kernel[
            np.arange(n_bins),
            destinations,
        ] = 1.0

        return kernel

    interior_cdf = ndtr(
        (
            edges[None, 1:-1]
            - next_mean[:, None]
        ) / sigma
    )

    cumulative = np.concatenate(
        [
            np.zeros((n_bins, 1)),
            interior_cdf,
            np.ones((n_bins, 1)),
        ],
        axis=1,
    )

    kernel = np.maximum(
        np.diff(cumulative, axis=1),
        0.0,
    )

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
            "Transition kernel is not stochastic"
        )

    return kernel


def collapse_to_three_states(distribution):
    """Map the fine-grid distribution to three states."""

    n_bins = len(distribution)

    distribution = validate_distribution(
        distribution, n_bins
    )

    burden_grid(n_bins)

    third = n_bins // 3

    probabilities = np.array([
        distribution[:third].sum(),
        distribution[third:2 * third].sum(),
        distribution[2 * third:].sum(),
    ])

    return probabilities


def advance_hidden_distribution(
    distribution,
    exposure,
    params,
    dt=1.0,
):
    """Advance the hidden sickness distribution one step.

    This function models the simulator's latent process.

    Do not interpret its result as a RAN-side belief
    unless the estimator has sufficient observations
    and an explicitly justified transition model.
    """

    n_bins = len(distribution)

    current = validate_distribution(
        distribution, n_bins
    )

    kernel = transition_kernel(
        exposure,
        params,
        dt=dt,
        n_bins=n_bins,
    )

    updated = current @ kernel

    updated /= updated.sum()

    _, centers = burden_grid(n_bins)

    return MarkovResult(
        distribution=updated,
        state_probabilities=collapse_to_three_states(
            updated
        ),
        mean_burden=float(
            updated @ centers
        ),
    )
