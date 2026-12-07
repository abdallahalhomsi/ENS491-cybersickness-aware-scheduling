"""Track one motion-blind fine-grid belief per active RAN user."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from src.markov.interface import (
    DEFAULT_BINS,
    collapse_to_three_states,
    initial_distribution,
    validate_distribution,
)
from src.markov.ran_prediction import (
    MOTION_LEVELS,
    MOTION_WEIGHTS,
    RANObservation,
    predict_next,
)


@dataclass(frozen=True)
class BeliefEstimate:
    """Published probabilities and telemetry status at a window boundary.

    timestamp_s is the boundary processed. belief_timestamp_s is the most
    recent boundary at which the belief was initialized or propagated.
    """

    comfortable: float
    mild: float
    high: float
    risk: float
    timestamp_s: int
    belief_timestamp_s: int
    stale: bool


@dataclass
class _UserBelief:
    distribution: np.ndarray
    estimate: BeliefEstimate


def _high_probability(comfortable: float, mild: float, high: float) -> float:
    return high


def _validate_timestamp(timestamp_s: int) -> None:
    if type(timestamp_s) is not int or timestamp_s < 0:
        raise ValueError("timestamp_s must be a nonnegative integer second")


class RANBeliefEstimator:
    """One-second forward prediction from completed RAN telemetry windows.

    The caller supplies the delay reference in milliseconds. Motion levels
    and weights describe a single offline population prior for all users.
    Their numerical validation is delegated to predict_next on propagation.
    The risk callable receives Comfortable, Mild, and High probabilities.
    Use a deterministic risk mapping over these probabilities and public
    constants. The user key is used solely to retrieve the prior belief.
    """

    def __init__(
        self,
        *,
        delay_reference_ms: float,
        initial_belief: Sequence[float] | np.ndarray | None = None,
        motion_levels: Sequence[float] = MOTION_LEVELS,
        motion_weights: Sequence[float] = MOTION_WEIGHTS,
        risk_mapping: Callable[[float, float, float], float] = _high_probability,
    ) -> None:
        if not isfinite(delay_reference_ms) or delay_reference_ms <= 0:
            raise ValueError("delay_reference_ms must be finite and positive")
        self._delay_reference_ms = delay_reference_ms
        prior = initial_distribution() if initial_belief is None else initial_belief
        distribution = validate_distribution(prior, DEFAULT_BINS)
        total = distribution.sum()
        if not np.isclose(total, 1.0, atol=1e-9, rtol=0.0):
            raise ValueError("Initial belief must sum to 1 within 1e-9")
        self._initial_belief = distribution / total
        self._motion_levels = tuple(motion_levels)
        self._motion_weights = tuple(motion_weights)
        self._risk_mapping = risk_mapping
        self._users: dict[Hashable, _UserBelief] = {}

    def _estimate(self, distribution: np.ndarray, timestamp_s: int) -> BeliefEstimate:
        probabilities = collapse_to_three_states(distribution)
        probabilities /= probabilities.sum()
        comfortable, mild, high = map(float, probabilities)
        risk = float(self._risk_mapping(comfortable, mild, high))
        if not isfinite(risk) or not 0.0 <= risk <= 1.0:
            raise ValueError("Risk mapping must return a finite value in [0, 1]")
        return BeliefEstimate(
            comfortable, mild, high, risk, timestamp_s, timestamp_s, False
        )

    def initialize_user(
        self, user_id: Hashable, *, timestamp_s: int
    ) -> BeliefEstimate:
        """Start tracking at the boundary before the first telemetry window."""
        if user_id in self._users:
            raise ValueError("User is already tracked")
        return self._start_session(user_id, timestamp_s)

    def reset_user(self, user_id: Hashable, *, timestamp_s: int) -> BeliefEstimate:
        """Start a new session for an existing user with a fresh prior."""
        if user_id not in self._users:
            raise KeyError(user_id)
        return self._start_session(user_id, timestamp_s)

    def _start_session(self, user_id: Hashable, timestamp_s: int) -> BeliefEstimate:
        _validate_timestamp(timestamp_s)
        distribution = self._initial_belief.copy()
        estimate = self._estimate(distribution, timestamp_s)
        self._users[user_id] = _UserBelief(distribution, estimate)
        return estimate

    def remove_user(self, user_id: Hashable) -> None:
        """End tracking and discard the session belief."""
        del self._users[user_id]

    def get_estimate(self, user_id: Hashable) -> BeliefEstimate:
        return self._users[user_id].estimate

    def get_belief(self, user_id: Hashable) -> np.ndarray:
        """Return a copy of the full estimated, 300-bin distribution."""
        return self._users[user_id].distribution.copy()

    def update_user(
        self,
        user_id: Hashable,
        *,
        timestamp_s: int,
        delay_ms: float | None = None,
        deadline_expiry_ratio: float | None = None,
        on_time_delivery_ratio: float | None = None,
    ) -> BeliefEstimate:
        """Process the completed window [timestamp_s - 1, timestamp_s).

        Submit each window in order. For gaps, submit missing windows as
        such. Missing delay or expiry holds the belief and marks it stale.
        Invalid telemetry raises without consuming the window. The optional
        on-time ratio is validated and has no role in the transition.
        The producer must finalize telemetry at the window boundary and
        exclude later events. This method checks order, not event provenance.
        """
        current = self._users[user_id]
        previous = current.estimate
        _validate_timestamp(timestamp_s)
        if timestamp_s != previous.timestamp_s + 1:
            raise ValueError("Expected the next consecutive one-second window")

        if delay_ms is not None and (not isfinite(delay_ms) or delay_ms < 0):
            raise ValueError("delay_ms must be finite and nonnegative")
        for name, ratio in (
            ("deadline_expiry_ratio", deadline_expiry_ratio),
            ("on_time_delivery_ratio", on_time_delivery_ratio),
        ):
            if ratio is not None and (not isfinite(ratio) or not 0.0 <= ratio <= 1.0):
                raise ValueError(f"{name} must be finite and in [0, 1]")

        if delay_ms is None or deadline_expiry_ratio is None:
            estimate = replace(previous, timestamp_s=timestamp_s, stale=True)
            current.estimate = estimate
            return estimate

        observation = RANObservation(
            delay=min(delay_ms / self._delay_reference_ms, 1.0),
            expiry=deadline_expiry_ratio,
        )
        result = predict_next(
            current.distribution, observation, self._motion_levels, self._motion_weights
        )
        distribution = result["distribution"]
        estimate = self._estimate(distribution, timestamp_s)
        self._users[user_id] = _UserBelief(distribution, estimate)
        return estimate
