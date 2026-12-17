# ENS491 three-state RAN belief estimator

**Status:** standalone Python estimator and synthetic validation. The existing 300-bin estimator, empirical dynamics, and scheduler are unchanged. This is a controlled, prediction-only hidden-state model. It is not a clinically calibrated sickness predictor or a new scheduler result.

## States, startup, and update

The vector order is `(Comfortable, Mild, High)`, corresponding to Dense-FMS ratings `0`, `1–6`, and `7–20` in the [empirical handover](../../three_state_model/EMPIRICAL_MODEL_HANDOVER.md). The thresholds define this analysis only; they are not clinical cutoffs or the previous model's equal-thirds burden bins. Each new session starts with the public prior `(424/428, 4/428, 0)`. It is the distribution of the first finite FMS ratings in the [tracked audit](../../results/tables/dense_fms_dataset_audit.csv), not an observation about the current user. The sessions may share filename grouping IDs; first recorded ratings need not be exact time-zero ratings, and the prior should not be used to claim zero High probability at an arbitrary mid-session start. A different public population prior can be configured and must sum to one. Do not feed in per-user privileged state.

For window end time `t`, let `x_t` describe the completed interval `[t−60, t)`. Update the prior at the start of that interval with the transition for that window:

```text
b_t[j] = sum_i b_(t-60)[i] * P_60(x_t)[i, j]
risk_t = b_t[2]
```

Matrices are row-stochastic, with current state on the rows and next state on the columns. The estimator uses [Abdallah's empirical implementation](../../three_state_model/empirical_markov.py) directly, not the provisional v0.1 matrices. Good means both delay ≤ 20 ms and expiry ratio ≤ .02. If not Good, Moderate means both delay ≤ 50 ms and expiry ratio ≤ .08; otherwise Poor. Good/Moderate/Poor use the existing −0.5/0/+0.5 tilts of the public 60-second baseline.

For baseline matrix $P^0$ and tilt $\theta$, use the state indices 0, 1, 2 in the order above. Apply the tilt to each entry and normalize each row as in [tilt_matrix](../../three_state_model/sensitivity_analysis.py).

$$
P^{(\theta)}_{ij} =
\frac{P^0_{ij}\exp(\theta(j-i))}
{\sum_{k=0}^{2}P^0_{ik}\exp(\theta(k-i))}.
$$

The moderate label is a scenario convention: the baseline was not estimated from measured moderate-network sessions. The data do not identify those thresholds or tilt effects. The checked-in 30- and 90-second estimates are distinct horizons; neither is applied once per second or converted. The scheduler may read a cached estimate at any cadence without another transition. Beyond 180 seconds the stationary model extrapolates past the empirical analysis horizon.

## Python contract and simulator handoff

The [tracker](../../three_state_model/ran_belief.py) lives next to the empirical model and uses its existing flat module layout. From the repository root add `three_state_model` to Python's module search path, or run the example from that directory. The implementation never opens a socket, simulator module, or participant-data file; the transition dependency loads only the committed aggregate model JSON.

- `initialize_user(session_key, timestamp_s=...)`: pass a hashable session key, preferably a pair of user and session identifiers, and the start boundary as a nonnegative integer second on the simulation or session clock. The key only indexes beliefs. Duplicate initialization is invalid.
- `update_user(session_key, timestamp_s=..., delay_ms=..., deadline_expiry_ratio=...)`: submit each completed 60-second window in order. Delay is finite, nonnegative milliseconds, with no normalization or clipping. Expiry is a fraction in [0,1], not a percent. Provisional producer rule: use mean delay over eligible completed measurements available at closing and expired units divided by all eligible units whose deadlines fall in the window. Missing or zero denominators are unavailable, not zero; use `None`. An end-to-end receipt or deadline that the RAN cannot observe is not allowed. Late events do not revise old estimates. Invalid values, duplicate/out-of-order/early timestamps, and skipped boundaries are rejected without consuming the window. Callers must serialize events for a session.
- `get_estimate(session_key)`: read immutable `probabilities` and `risk` plus `timestamp_s`, `last_telemetry_s`, `regime`, `missing_windows` and `stale`. `remove_user(session_key)` drops state. To restart, use a new session key or remove and initialize. Access or updates for unknown keys raise `KeyError`.
- **Missing telemetry policy for this prototype:** submit an explicit window with a missing field. Propagate once with the un-tilted empirical baseline and mark `baseline_missing`, `stale=True`, retaining the last usable timestamp and counting the fallback. This keeps the belief on the right clock without inventing a network regime. A valid next window clears the latest-window stale flag, but prior fallback uncertainty is not erased; the counter remains. An initialized belief is stale until the first usable window. Between calls the clock does not advance inside the estimator; the caller must assess age and submit missing windows. A publication with a stale or fallback-contaminated history is not evidence for prioritizing an individual.

The RAN may use only causally available session identifiers, window boundaries, and demonstrably observed local delay and expiry measurements. Actual FMS/SSQ, latent simulator state, future events, user susceptibility, headset motion or unverified end-to-end feedback are not valid inputs. The estimator enforces the input shape and monotone boundaries; it cannot tell whether a caller mislabeled privileged or future measurements as RAN telemetry.

### Numerical reference for Python–C++ verification

```python
from ran_belief import ThreeStateBeliefEstimator

estimator = ThreeStateBeliefEstimator()
estimator.initialize_user(("u1", "s1"), timestamp_s=0)
view = estimator.update_user(("u1", "s1"), timestamp_s=60,
                             delay_ms=35.0, deadline_expiry_ratio=0.03)
assert view.regime == "moderate" and not view.stale
print(view.probabilities)
```

Expected `(0.15921399217103505, 0.5818514316029822, 0.2589345762259828)`, with `risk = 0.2589345762259828`. Use row-vector multiplication with the full-precision `matrix_rows_current_cols_next` from `fms_transitions_60s.json` and compare within absolute tolerance `1e-12`. This is a tested Python reference, not a claim that the C++ adapter is implemented or parity-tested.

## Why there is no observation correction

With a justified per-state likelihood for a new signal, the correction would reweight predicted belief by `p(observation | state, exposure, history)` and normalize. [Existing research](HIDDEN_STATE_ESTIMATION_FINAL_REPORT.md) found no usable likelihood: Questset has network traces and pre/post SSQ but lacks repeated synchronized sickness labels and matching delivery/deadline records, while Dense-FMS has repeated symptom observations without matched RAN telemetry. Network delay and expiry already condition the transition; using the same exposure as a separate state measurement would count it twice. The old synthetic observation experiment is evidence about a simulated likelihood only, not justification for deployment. Retain prediction-only estimation. A future correction needs a timely observable with incremental information supported by matched data.

## Validation

From the repository root, run both test suites (51 repository tests and 30 three-state tests, 81 total), then run the synthetic replay.

```bash
python -B -m unittest discover -s tests -p 'test_*.py' -v
python -B -m unittest discover -s three_state_model -p 'test_*.py' -v
python -B three_state_model/validate_ran_belief.py
```

The replay uses seed 491, 6,000 independently sampled synthetic sessions on six fixed network histories, and scores all three forecast boundaries (60/120/180 s; 18,000 correlated-within-session rows). The state sampler uses a separate predictive path; hidden states go only to scoring. Multiclass Brier is the sum of squared errors across states (not divided by three). NLL clips scored probabilities below `1e-15`. Mean entropy in nats describes predictive spread, and High ECE is 10-bin equal-width descriptive calibration. There are no confidence intervals here; repeated windows are not independent samples.

| Synthetic world / forecast | Accuracy | Brier | NLL | Mean entropy | High ECE | Mean P(High) / High frequency |
|---|---:|---:|---:|---:|---:|---:|
| Matched, with telemetry | .60672 | .50446 | .80727 | .80140 | .00703 | .49654 / .50089 |
| Matched, baseline only | .59883 | .51956 | .83142 | .81575 | .01082 | .49061 / .50089 |
| Matched, middle window missing | .59433 | .51119 | .81654 | .81302 | .01707 | .48834 / .50089 |
| Zero true network effect, with scenario tilts | .59533 | .52935 | .84621 | .80140 | .04727 | .49654 / .49556 |
| Zero true network effect, baseline only | .60344 | .51107 | .81565 | .81575 | .00501 | .49061 / .49556 |
| Shifted true startup (.80, .15, .05), with original prior | .60783 | .50171 | .79964 | .80140 | .03630 | .49654 / .53283 |

A matched simulator rewards correct transition assumptions by construction: its proper scores improve over the baseline-only forecast. With no true network effect the tilted estimator scores worse than baseline. Missing telemetry degrades matched-world Brier/NLL, and the shifted startup underpredicts High despite slightly better overall proper scores in this particular mix. Those results identify sensitivity to assumptions, not improvements in human forecasting or network scheduling. Abdallah's held-out FMS comparisons evaluate the transition model given observed FMS origins; they do not validate RAN-only beliefs or network effects. Unit tests separately verify the exact matrix product, normalized mass, immutable outputs, session isolation, gap handling, causal prefix invariance, and rejection of invalid input. Stronger claims would require synchronized human observations and genuinely available RAN measurements.

## Before scheduler integration

- Confirm the model, severity thresholds, network tilts and startup prior with Abdallah.
- Agree with Manaal on the observable delay endpoint, measurement unit, window aggregation and deadline-expiry denominator.
- Approve the missing-window fallback and decide when the scheduler may use stale estimates or estimates with prior missing windows.
- Keep the implementations separate until the team approves these decisions and verifies Python?C++ parity.
