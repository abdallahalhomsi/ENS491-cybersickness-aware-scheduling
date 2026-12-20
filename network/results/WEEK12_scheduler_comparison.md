# Week 12 — Scheduler Comparison: FIFO, EDF, and the Shared-Model Negative Result

## Summary

This week we completed the first end-to-end scheduler comparison using the confirmed three-state belief estimator (Rand) and the empirical transition matrices (Abdallah). The results establish two findings: a working baseline comparison between FIFO and EDF, and a valid negative result showing that belief-aware scheduling is indistinguishable from EDF under the shared transition model.

---

## 1. What Was Built

### 1.1 Three-state belief estimator in C++

The C++ estimator implements Rand's confirmed update equation:

\[
b(t+60)[j] = \sum_i b(t)[i] \cdot P(\text{regime})[i][j]
\]

with:
- **States:** Comfortable (0), Mild (1), High (2)
- **Risk score:** \(P(\text{High}) = b[2]\)
- **Regime classification:** Good (delay ≤ 20 ms AND expiry ≤ 0.02), Moderate (delay ≤ 50 ms AND expiry ≤ 0.08, excluding Good), Poor (otherwise)
- **Tilt:** \(\theta = -0.5\) Good, \(0\) Moderate, \(+0.5\) Poor, via Abdallah's exponential tilt formula
- **Baseline matrix:** Rand's confirmed 3×3 empirical matrix from `fms_transitions_60s.json`
- **Missing telemetry:** submit explicit missing window → un-tilted baseline, `stale = true`

### 1.2 Parity verification

The C++ estimator was verified against Rand's Python reference values. For the Moderate regime (delay = 35 ms, expiry = 0.03), the confirmed parity value is:

\[
P(\text{High}) = 0.2589345762259828
\]

C++ output matched to six decimal places (0.258935). All three regimes (Good, Moderate, Poor) triggered in a single run, with monotonic belief growth across five 60-second windows.

### 1.3 Per-frame simulation

The simulation models per-frame service at 1 ms slot resolution:

- Frame arrival: 60 Hz per user → 16.67 ms interval
- Per-user deadline budgets: 30 ms (User 1), 25 ms (User 2), 20 ms (User 3)
- Service capacity: 150 frames/s total (congestion is real: 180 frames/s arriving)
- Telemetry (delay, expiry) computed causally from actual service outcomes — not hardcoded
- Tie-breaking: same-time arrivals shuffled randomly

### 1.4 Scheduling policies

- **FIFO:** serve in arrival order
- **EDF:** serve earliest deadline first
- **Belief-aware:** priority \(= \frac{1 + \alpha R_i}{\max(D_i - t, \epsilon)}\); falls back to EDF when `stale = true`
- **Sanity check:** \(\alpha = 0\) must reproduce EDF exactly

---

## 2. Results

### 2.1 FIFO vs EDF (no belief term)

| Policy | User 1 on-time | User 2 on-time | User 3 on-time | Jain fairness |
|---|---|---|---|---|
| FIFO | 0.897 | 0.775 | 0.600 | 0.975 |
| EDF | 0.744 | 0.761 | 0.787 | 0.999 |

EDF prioritizes the tightest deadline (User 3), improving its on-time ratio from 0.60 to 0.79 at the cost of User 1. FIFO serves arrival order, which benefits User 1. Jain fairness is higher under EDF.

### 2.2 Belief-aware scheduling

The α sweep tested α = 0, 0.5, 1, 2, 10, 50, 100, and 500, using Abdallah's proposed initial susceptibility beliefs:

- User 1 (high susceptibility): (0.50, 0.40, 0.10)
- User 2 (medium): (0.80, 0.15, 0.05)
- User 3 (low): (0.95, 0.04, 0.01)

**Result:** Every α > 0 produced byte-for-byte identical results to EDF. The α = 0 case correctly reproduced EDF, confirming the sanity check.

**Final belief convergence:**

| User | Final P(High) |
|---|---|
| User 1 | 0.8759 |
| User 2 | 0.8717 |
| User 3 | 0.8693 |

The differences are less than 1%.

### 2.3 Explanation

In the priority formula, the numerator varies by less than 1% across users, while the deadline slack in the denominator varies by 50% (20 ms vs 30 ms). Even at α = 500, the numerator difference is smaller than the denominator difference, so deadline urgency always dominates. This is a mathematical property of the current model, not a code bug.

---

## 3. Interpretation

This is a **valid negative result** and was predicted by Rand when she noted that different initial beliefs represent different *starting discomfort levels*, not different susceptibility, and that the beliefs would converge under a shared transition model.

**Under a shared transition model, the belief state converges within 5 windows, and belief-aware scheduling becomes indistinguishable from EDF for any risk weight.**

This supports the professor's point that the model must capture susceptibility, not just initial belief offsets. To make belief-aware scheduling meaningfully different from EDF, the transition model must be **susceptibility-dependent** — so beliefs diverge and remain diverged.

---

## 4. Next Step (Conditional on Professor's Approval)

The next step is to request susceptibility-dependent transition matrices from Rand, using her exponential tilting mechanism with a per-user susceptibility parameter. Once available, the C++ estimator can be extended to accept per-user susceptibility, and the belief policy will be rerun with α = 1.

**This is only proposed as the next step, pending the professor's agreement.** The negative result from this week will be reported as-is in the presentation, with the susceptibility-dependent transition work identified as the proposed continuation.

---

