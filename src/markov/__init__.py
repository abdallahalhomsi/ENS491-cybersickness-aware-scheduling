
"""ENS491 Markov-based cybersickness dynamics.

This module implements simulated sickness-state evolution
and transition matrices.

Belief tracking is developed separately by Rand.
Scheduling integration is developed separately by Manal.
"""

from .dynamics import (
    Exposure,
    DynamicsParameters,
    lin_queue_step,
    latent_step,
    deterministic_next,
)

from .transitions import (
    transition_matrix,
    classify_burden,
    STATE_NAMES,
)
