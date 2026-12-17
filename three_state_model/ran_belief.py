"""Standalone prediction-only RAN belief tracker for the 60 s empirical model."""

from dataclasses import dataclass
from math import isfinite
from typing import Dict, Hashable, Optional, Sequence, Tuple

from discomfort_markov import STATES, classify_network, predict_next
from empirical_markov import BASELINE, metadata, transition_matrix

WINDOW_SECONDS = metadata["sample_interval_seconds"]
# First finite FMS in the committed Dense-FMS audit: 424/4/0 of 428 sessions.
DEFAULT_PRIOR = (424 / 428, 4 / 428, 0.0)
Belief = Tuple[float, float, float]


@dataclass(frozen=True)
class BeliefEstimate:
    """Published at a completed boundary; risk is the model's High mass."""

    probabilities: Belief  # Comfortable, Mild, High
    timestamp_s: int
    last_telemetry_s: Optional[int]
    regime: str  # initial, good, moderate, poor, or baseline_missing
    missing_windows: int

    @property
    def risk(self) -> float:
        return self.probabilities[2]

    @property
    def stale(self) -> bool:
        """True if the latest boundary has no usable telemetry."""
        return self.last_telemetry_s != self.timestamp_s


def _validate_timestamp(timestamp_s: int) -> None:
    if type(timestamp_s) is not int or timestamp_s < 0:
        raise ValueError("timestamp_s must be a nonnegative integer second")


def _check_input(value: Optional[float], name: str, maximum: float) -> None:
    if value is not None and (
        isinstance(value, bool) or not isfinite(value) or not 0 <= value <= maximum
    ):
        raise ValueError(f"{name} must be finite and in [0, {maximum}]")


class ThreeStateBeliefEstimator:
    """Track independent sessions using only completed public RAN windows.

    Keys identify sessions but do not affect dynamics. Callers own telemetry
    provenance, clock conversion, and serialization. The startup prior is
    public and shared across sessions, not a user-specific observation.
    """

    def __init__(self, initial_belief: Sequence[float] = DEFAULT_PRIOR) -> None:
        prior = tuple(initial_belief)
        if (
            len(prior) != len(STATES)
            or any(not isfinite(p) or not 0 <= p <= 1 for p in prior)
            or abs(sum(prior) - 1) > 1e-9
        ):
            raise ValueError("initial_belief must be three probabilities summing to 1")
        total = sum(prior)
        self._prior: Belief = tuple(p / total for p in prior)
        self._sessions: Dict[Hashable, BeliefEstimate] = {}

    def initialize_user(self, session_key: Hashable, *, timestamp_s: int) -> BeliefEstimate:
        """Start a new VR session before its first window."""
        _validate_timestamp(timestamp_s)
        if session_key in self._sessions:
            raise ValueError("Session already exists")
        estimate = BeliefEstimate(self._prior, timestamp_s, None, "initial", 0)
        self._sessions[session_key] = estimate
        return estimate

    def get_estimate(self, session_key: Hashable) -> BeliefEstimate:
        """Read the last published estimate without evolving the model."""
        return self._sessions[session_key]

    def remove_user(self, session_key: Hashable) -> None:
        """End a session; initialization starts a new prior if the key is reused."""
        del self._sessions[session_key]

    def update_user(
        self, session_key: Hashable, *, timestamp_s: int,
        delay_ms: Optional[float] = None, deadline_expiry_ratio: Optional[float] = None,
    ) -> BeliefEstimate:
        """Consume one interval [timestamp_s - 60, timestamp_s).

        Pass None explicitly for an unavailable aggregate; a completely
        missing interval can be submitted with both inputs omitted. Use the
        un-tilted baseline once per missing interval but flag the estimate.
        Invalid or nonconsecutive records leave the session unchanged.
        """
        current = self._sessions[session_key]
        _validate_timestamp(timestamp_s)
        if timestamp_s != current.timestamp_s + WINDOW_SECONDS:
            raise ValueError(f"Expected the next consecutive {WINDOW_SECONDS}-second boundary")
        _check_input(delay_ms, "delay_ms", float("inf"))
        _check_input(deadline_expiry_ratio, "deadline_expiry_ratio", 1.0)
        if delay_ms is None or deadline_expiry_ratio is None:
            matrix, regime = BASELINE, "baseline_missing"
            last_telemetry_s = current.last_telemetry_s
            missing_windows = current.missing_windows + 1
        else:
            matrix = transition_matrix(delay_ms, deadline_expiry_ratio)
            regime = classify_network(delay_ms, deadline_expiry_ratio)
            last_telemetry_s = timestamp_s
            missing_windows = current.missing_windows
        estimate = BeliefEstimate(
            predict_next(current.probabilities, matrix), timestamp_s,
            last_telemetry_s, regime, missing_windows,
        )
        self._sessions[session_key] = estimate
        return estimate
