
"""Stochastic cybersickness dynamics for ENS491.

The original sickness-queue equation is reproduced separately
from our proposed Markov-model extension.

Proposed normalized model:

z[n+1] = clip(
    z[n] + dt * (g(exposure) - recovery(z[n])) + noise,
    0, 1
)

All default parameters are illustrative, not empirically calibrated.
"""

from dataclasses import dataclass
from math import sqrt

import numpy as np


@dataclass(frozen=True)
class Exposure:
    """Normalized exposure signals between 0 and 1."""

    motion: float = 0.0
    optical_flow: float = 0.0
    delay: float = 0.0
    expiry: float = 0.0

    def __post_init__(self):
        for name in (
            "motion",
            "optical_flow",
            "delay",
            "expiry",
        ):
            value = getattr(self, name)

            if (
                not np.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(
                    f"{name} must be between 0 and 1"
                )


@dataclass(frozen=True)
class DynamicsParameters:
    """Illustrative model parameters, not fitted values."""

    motion_weight: float = 0.10
    flow_weight: float = 0.10
    delay_weight: float = 0.06
    expiry_weight: float = 0.12
    interaction_weight: float = 0.04

    recovery_base: float = 0.10
    recovery_state: float = 0.0

    noise_sd: float = 0.15

    def __post_init__(self):
        for name, value in vars(self).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(
                    f"{name} must be finite and nonnegative"
                )


def lin_queue_step(
    q_previous: float,
    head_rotation: float,
    optical_flow: float,
    fov_ratio: float,
    dof_flag: float,
    k_dof: float,
    adaptation: float,
    queue_capacity: float,
) -> float:
    """
    Reproduce the sickness-queue equation referenced
    in the professor's presentation.

    Q_t = Q_(t-1)
        + ((R + F) * s * (1 - k_dof*y) - Omega) / q_s

    FoV and DoF are not RAN scheduling controls
    in our proposed architecture.
    """

    args = (
        q_previous,
        head_rotation,
        optical_flow,
        fov_ratio,
        dof_flag,
        k_dof,
        adaptation,
        queue_capacity,
    )

    if not all(np.isfinite(v) for v in args):
        raise ValueError("Non-finite queue input")

    if queue_capacity <= 0:
        raise ValueError(
            "Queue capacity must be positive"
        )

    if (
        head_rotation < 0
        or optical_flow < 0
        or adaptation < 0
    ):
        raise ValueError(
            "Stimuli and adaptation must be nonnegative"
        )

    accumulation = (
        (head_rotation + optical_flow)
        * fov_ratio
        * (1.0 - k_dof * dof_flag)
    )

    return (
        q_previous
        + (accumulation - adaptation)
        / queue_capacity
    )


def stimulus_rate(
    exposure: Exposure,
    params: DynamicsParameters,
) -> float:
    """
    Proposed stimulus accumulation function.

    Includes:
    - Motion
    - Optical flow
    - Network delay
    - Frame expiry
    - Motion/expiry interaction

    Relationships are hypothetical until calibrated.
    """

    return (
        params.motion_weight * exposure.motion
        + params.flow_weight * exposure.optical_flow
        + params.delay_weight * exposure.delay
        + params.expiry_weight * exposure.expiry
        + params.interaction_weight
        * exposure.motion
        * exposure.expiry
    )


def drift(
    burden: float,
    exposure: Exposure,
    params: DynamicsParameters,
) -> float:

    if (
        not np.isfinite(burden)
        or not 0 <= burden <= 1
    ):
        raise ValueError(
            "Sickness burden must be between 0 and 1"
        )

    recovery = (
        params.recovery_base
        + params.recovery_state * burden
    )

    return (
        stimulus_rate(exposure, params)
        - recovery
    )


def deterministic_next(
    burden: float,
    exposure: Exposure,
    params: DynamicsParameters,
    dt: float = 1.0,
) -> float:
    """Calculate next burden without stochastic noise."""

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive")

    next_burden = (
        burden
        + dt * drift(burden, exposure, params)
    )

    return float(
        np.clip(next_burden, 0, 1)
    )


def latent_step(
    burden: float,
    exposure: Exposure,
    params: DynamicsParameters,
    rng: np.random.Generator,
    dt: float = 1.0,
) -> float:
    """
    Sample the next hidden sickness burden.

    The sampled ground-truth state is for simulation
    and must not be exposed to the RAN scheduler.
    """

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive")

    mean = (
        burden
        + dt * drift(burden, exposure, params)
    )

    noise = (
        params.noise_sd
        * sqrt(dt)
        * rng.normal()
    )

    return float(
        np.clip(mean + noise, 0, 1)
    )
