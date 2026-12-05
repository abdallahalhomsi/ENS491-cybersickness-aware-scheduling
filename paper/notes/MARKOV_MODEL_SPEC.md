
# ENS491 — Markov-Based Cybersickness Model

## 1. Objective

Develop a stochastic, time-evolving cybersickness model
that can be integrated with network-aware scheduling.

The actual sickness state is hidden from the RAN scheduler.

The scheduler must operate using estimated probabilities
rather than the simulated ground-truth sickness state.

## 2. Original Sickness-Queue Equation

Reference:

Lin, Yang & Liao (2025)
Mobile Tile-Based 360° Video Multicast With
Cybersickness Alleviation.

Q(t) = Q(t-1)
     + ((R + F) * s * (1 - k_dof*y) - Omega) / q_s

Variables:

- R: normalized head rotation
- F: weighted optical flow
- s: field-of-view shrinking ratio
- y: depth-of-field simulation flag
- Omega: adaptation rate
- q_s: sickness-queue capacity

The original equation is reproduced in dynamics.py.

The FoV and DoF controls are not available to
our RAN scheduler in the proposed architecture.

## 3. Proposed Extended Model

z[n+1] = clip(
    z[n] + dt * (g[n] - rho[n]) + epsilon[n],
    0, 1
)

Where:

z = normalized sickness burden
g = sickness stimulus accumulation
rho = recovery/adaptation
epsilon = stochastic noise

Our initial stimulus function:

g = w_m*m
  + w_f*f
  + w_d*d
  + w_e*e
  + w_me*m*e

Variables:

m = normalized motion
f = normalized optical flow
d = normalized network delay
e = normalized frame expiry

Recovery:

rho(z) = rho_0 + rho_1*z

Noise:

epsilon ~ Normal(0, noise_sd*sqrt(dt))

These are proposed extensions, not equations
validated by the original paper.

Network-to-sickness coefficients are currently
illustrative and must be investigated.

## 4. Markov State Definitions

S0: Comfortable
    0 <= z < 1/3

S1: Mild
    1/3 <= z < 2/3

S2: High
    2/3 <= z <= 1

State centers:

c = (1/6, 1/2, 5/6)

We derive approximate transition probabilities
using the Gaussian cumulative distribution function.

Each transition matrix must:

- Have shape 3x3.
- Contain nonnegative probabilities.
- Have rows that sum to 1.
- Depend on the chosen exposure conditions.

## 5. Responsibilities

Abdallah:
- Sickness dynamics
- Transition matrices
- Dataset investigation
- Calibration and parameter sensitivity

Rand:
- Belief-state estimation
- Hidden Markov filtering
- Observation models

Manal:
- Network simulation
- Scheduling integration
- Network exposure inputs

## 6. Limitations

All initial parameters are illustrative.

Questset provides movement and pre/post SSQ
measurements but does not provide observed
second-by-second sickness states.

The original motion/traffic recordings do not
automatically establish that network delay
causes changes in sickness.

Packet size must not be treated as optical flow.

Simulated true sickness must remain inaccessible
to the RAN scheduler.

The updated repository includes Kennedy-corrected
SSQ scoring; older benchmark results should not
be compared directly with newer results without
checking label and evaluation compatibility.

## 7. Initial Experiments

1. Reproduce the original sickness-queue equation.
2. Generate good-exposure transition matrix.
3. Generate poor-exposure transition matrix.
4. Verify row-stochastic probability matrices.
5. Simulate 180 seconds of sickness evolution.
6. Verify state transitions and reproducibility.

## 8. Future Experiments

- Alternative recovery functions
- Nonlinear stimulus accumulation
- Individual adaptation variability
- Network/motion interaction effects
- State discretization sensitivity
- Parameter calibration feasibility
- Comparison with Questset SSQ endpoints
- Integration with belief-based scheduling

## 9. Run Commands

python3 -m unittest tests.test_markov_dynamics -v

python3 -m src.markov.simulate

Outputs:

results/markov/good_transition_matrix.csv
results/markov/poor_transition_matrix.csv
results/markov/demo_hidden_trajectory.csv
