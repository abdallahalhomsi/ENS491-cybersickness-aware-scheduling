"""Experimental 300-bin predictors with public latent population models."""

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from scipy.special import xlogy

from src.markov.dynamics import Exposure
from src.markov.interface import (
    DEFAULT_BINS,
    burden_grid,
    collapse_to_three_states,
    initial_distribution,
    transition_kernel,
    validate_distribution,
)
from src.markov.public_parameters import SCENARIO_PARAMS
from src.markov.ran_prediction import MOTION_LEVELS, MOTION_WEIGHTS, RANObservation


Model = Literal["fixed", "redrawn", "persistent_type", "persistent_motion"]
MODELS: tuple[Model, ...] = ("fixed", "redrawn", "persistent_type", "persistent_motion")
TYPE_WEIGHTS = (0.25, 0.50, 0.25)
TYPE_PARAMS = tuple(
    replace(SCENARIO_PARAMS, recovery_base=SCENARIO_PARAMS.recovery_base * scale)
    for scale in (0.8, 1.0, 1.2)
)
MOTION_PERSISTENCE = 0.9
_EDGES, _CENTERS = burden_grid()


@dataclass(frozen=True)
class PredictiveSummary:
    state_probabilities: tuple[float, float, float]
    mean: float
    variance: float
    standard_deviation: float
    entropy_nats: float
    quantiles: tuple[float, float, float]
    interval_90: tuple[float, float]


def summarize(belief: np.ndarray) -> PredictiveSummary:
    """Report midpoint moments, 5/50/95% quantiles and bin-edge coverage."""
    belief = validate_distribution(belief, DEFAULT_BINS)
    belief = belief / belief.sum()
    mean = float(belief @ _CENTERS)
    variance = float(belief @ (_CENTERS - mean) ** 2)
    indices = np.searchsorted(belief.cumsum(), [0.05, 0.50, 0.95], side="left")
    return PredictiveSummary(
        state_probabilities=tuple(map(float, collapse_to_three_states(belief))),
        mean=mean,
        variance=variance,
        standard_deviation=float(np.sqrt(variance)),
        entropy_nats=float(-xlogy(belief, belief).sum()),
        quantiles=tuple(map(float, _CENTERS[indices])),
        interval_90=(float(_EDGES[indices[0]]), float(_EDGES[indices[-1] + 1])),
    )


def motion_transition(persistence: float = MOTION_PERSISTENCE) -> np.ndarray:
    """Stationary regime matrix, with rows for current motion."""
    if not 0 <= persistence <= 1:
        raise ValueError("Motion persistence must be in [0, 1]")
    return persistence * np.eye(len(MOTION_LEVELS)) + (1 - persistence) * np.asarray(
        MOTION_WEIGHTS
    )


def _motion_kernels(observation, params):
    return np.stack([
        transition_kernel(
            Exposure(motion=motion, delay=observation.delay, expiry=observation.expiry),
            params,
        )
        for motion in MOTION_LEVELS
    ])


def _motion_marginal(observation, params):
    return np.einsum("k,kij->ij", MOTION_WEIGHTS, _motion_kernels(observation, params))


class UncertainPredictor:
    """Forward-only predictor configured from public assumptions.

    Stateful instances consume completed network observations in order.
    For the motion model each row is joint mass over regime and burden.
    For the type model each row is burden mass conditional on one type.
    """

    def __init__(self, model: Model):
        if model not in MODELS:
            raise ValueError(f"Unknown experimental model: {model}")
        self.model = model
        self._regime_transition = motion_transition() if model == "persistent_motion" else None
        prior = initial_distribution()
        if model == "persistent_type":
            self._belief = np.tile(prior, (len(TYPE_WEIGHTS), 1))
        elif model == "persistent_motion":
            self._belief = np.outer(MOTION_WEIGHTS, prior)
        else:
            self._belief = prior
        self._kernels: dict[RANObservation, np.ndarray] = {}

    def build_kernel(self, observation: RANObservation) -> np.ndarray:
        """Build public kernels for one normalized network observation."""
        if self.model == "fixed":
            return _motion_marginal(observation, SCENARIO_PARAMS)
        if self.model == "persistent_motion":
            return _motion_kernels(observation, SCENARIO_PARAMS)
        type_kernels = np.stack([_motion_marginal(observation, params) for params in TYPE_PARAMS])
        if self.model == "redrawn":
            return np.einsum("k,kij->ij", TYPE_WEIGHTS, type_kernels)
        return type_kernels

    def update(self, observation: RANObservation) -> np.ndarray:
        """Return a new marginal belief after the completed window."""
        if not isinstance(observation, RANObservation):
            raise TypeError("Expected normalized RAN network observation")
        kernel = self._kernels.get(observation)
        if kernel is None:
            kernel = self.build_kernel(observation)
            # Keep this experimental cache bounded for non-repeating telemetry.
            if len(self._kernels) == 3:
                self._kernels.pop(next(iter(self._kernels)))
            self._kernels[observation] = kernel

        if self.model in ("fixed", "redrawn"):
            updated = self._belief @ kernel
            self._belief = updated / updated.sum()
            return self._belief.copy()

        updated = np.einsum("ki,kij->kj", self._belief, kernel)
        if self.model == "persistent_type":
            self._belief = updated / updated.sum(axis=1, keepdims=True)
            return np.asarray(TYPE_WEIGHTS) @ self._belief

        self._belief = self._regime_transition.T @ updated
        self._belief /= self._belief.sum()
        return self._belief.sum(axis=0)
