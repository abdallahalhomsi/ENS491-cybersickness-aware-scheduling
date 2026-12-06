"""Illustrative Markov configurations shared by simulation and RAN prediction."""

from dataclasses import replace

from .dynamics import DynamicsParameters


MOTION_ONLY_PARAMS = DynamicsParameters(
    motion_weight=0.018,
    flow_weight=0.0,
    delay_weight=0.0,
    expiry_weight=0.0,
    interaction_weight=0.0,
    recovery_base=0.004,
    recovery_state=0.002,
    noise_sd=0.012,
)

SCENARIO_PARAMS = replace(
    MOTION_ONLY_PARAMS,
    delay_weight=0.002,
    expiry_weight=0.004,
    interaction_weight=0.002,
)
