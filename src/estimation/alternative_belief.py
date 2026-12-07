"""Experimental startup priors and forward-only continuous particles."""
from __future__ import annotations

import numpy as np

from src.markov.dynamics import Exposure, drift
from src.markov.interface import DEFAULT_BINS, burden_grid, initial_distribution, validate_distribution
from src.markov.public_parameters import SCENARIO_PARAMS
from src.markov.ran_prediction import MOTION_LEVELS, MOTION_WEIGHTS, RANObservation


EDGES, CENTERS = burden_grid()


def startup_priors():
    """Illustrative population priors on the common 300-bin grid."""
    comfortable = (CENTERS < 1 / 3).astype(float)
    comfortable /= comfortable.sum()
    mild = ((CENTERS >= 1 / 3) & (CENTERS < 2 / 3)).astype(float)
    mild /= mild.sum()
    baseline = initial_distribution()
    return {
        "baseline": baseline,
        "broad_comfortable": comfortable,
        "some_mild": 0.8 * comfortable + 0.2 * mild,
        "startup_mixture": 0.5 * baseline + 0.4 * comfortable + 0.1 * mild,
    }


class ParticlePredictor:
    """Equal-weight predictive particles using public configurations only.

    The caller supplies one normalized observation for each completed window.
    There is no observation likelihood, weighting, or resampling.
    """

    def __init__(self, count: int, *, seed: int | np.random.SeedSequence, initial_belief=None):
        if type(count) is not int or count <= 0:
            raise ValueError("Particle count must be a positive integer")
        prior = initial_distribution() if initial_belief is None else initial_belief
        prior = validate_distribution(prior, DEFAULT_BINS)
        self._rng = np.random.default_rng(seed)
        self._particles = self._rng.choice(CENTERS, size=count, p=prior / prior.sum())

    @property
    def state_bytes(self) -> int:
        return self._particles.nbytes

    def update(self, observation: RANObservation) -> np.ndarray:
        """Advance continuous hypotheses and return their 300-bin histogram."""
        if type(observation) is not RANObservation:
            raise TypeError("Expected normalized RAN network observation")
        # The shared model's recovery is affine in burden. Compute the
        # intercept from its drift and apply the same slope to every particle.
        offsets = [
            drift(0.0, Exposure(motion=level, delay=observation.delay,
                                expiry=observation.expiry), SCENARIO_PARAMS)
            for level in MOTION_LEVELS
        ]
        count = len(self._particles)
        regimes = self._rng.choice(len(MOTION_LEVELS), size=count, p=MOTION_WEIGHTS)
        noise = SCENARIO_PARAMS.noise_sd * self._rng.standard_normal(count)
        self._particles = np.clip(
            self._particles + np.asarray(offsets)[regimes]
            - SCENARIO_PARAMS.recovery_state * self._particles + noise, 0, 1,
        )
        destinations = np.searchsorted(EDGES[1:-1], self._particles, side="right")
        return np.bincount(destinations, minlength=DEFAULT_BINS) / count
