# ENS491 — RAN estimator integration guide

## Integration contract

Use deterministic prediction with 300 internal burden bins, a one-second update interval, and `P(High)` as scheduling risk. The scheduler can consume the latest published risk at slot resolution. A 150-bin implementation is the first fallback candidate if native measurements and agreed error limits warrant it. The Python integration class is fixed at 300 bins.

| Input | Type, units, and existing behavior |
|---|---|
| `user_id` | Hashable session key. The Python API has one key, so a caller can use a tuple of user and session identifiers. |
| `timestamp_s` | Nonnegative Python `int`; the end of window `[timestamp_s-1, timestamp_s)`. The first update must be one second after initialization. Submit consecutive timestamps. |
| `delay_ms` | Finite nonnegative number in milliseconds, or `None` for missing. The estimator computes `d = min(delay_ms / delay_reference_ms, 1)`. The constructor requires a finite, strictly positive reference. |
| `deadline_expiry_ratio` | Finite number in `[0,1]`, or `None` for missing. The estimator uses it directly. Agree on due units and expiry before calculating the ratio. If the denominator is zero or unknown, pass missing. |
| `on_time_delivery_ratio` | Optional finite number in `[0,1]`. The estimator validates it and uses no term for it in the transition. |
| Public startup model | Optional 300-element nonnegative finite vector with absolute mass error at most `1e-9`. The constructor normalizes it and uses a separate copy for each session. The default is a nominal point mass at the center nearest `1/6` (bin 49 in the verified Python environment). |
| Public motion prior | Levels `(.15, .35, .55)` and weights `(.25, .50, .25)` by default. A custom prior must be offline, population-level, finite, and normalized. The predictor validates custom levels and weights on the first usable update. |

`initialize_user` starts an unused key. `reset_user` restarts an existing key at a supplied baseline timestamp with the configured prior. `remove_user` discards the key. Duplicate initialization raises `ValueError`. Access, reset, update, or removal for an unknown key raises `KeyError`. Caller-side serialization is required for concurrent events and resets.

An update with missing delay or expiry consumes the completed timestamp, holds both the belief and risk, sets `stale=True`, and preserves `belief_timestamp_s`. A later usable window advances once from that held belief. The estimator skips model evolution over the missing windows. Invalid numeric inputs, invalid timestamps, duplicate windows, and skipped or out-of-order windows raise without consuming the window. Submit placeholder missing records explicitly for time gaps. Validation of a supplied invalid on-time ratio still applies when other inputs are missing.

The output is a frozen `BeliefEstimate` containing `comfortable`, `mild`, `high`, `risk`, `timestamp_s`, `belief_timestamp_s`, and `stale`. The default `risk` equals `high`. The Python API permits a deterministic public risk mapping for experiments. Use the default for the agreed integration. `get_belief` returns a copy of the internal vector. Expected burden, variance, SD, entropy and quantiles are computed separately with the optional 300-bin `summarize()` diagnostic.

## Exact Python API and minimal example

```python
from src.estimation import BeliefEstimate, RANBeliefEstimator
from src.estimation.uncertain_belief import summarize

# 50 ms reproduces the example and fixture. The integration reference is pending.
estimator = RANBeliefEstimator(delay_reference_ms=50.0)
key = ("user-1", "session-1")
estimator.initialize_user(key, timestamp_s=0)
estimate: BeliefEstimate = estimator.update_user(
    key,
    timestamp_s=1,
    delay_ms=20.0,
    deadline_expiry_ratio=0.30,
    on_time_delivery_ratio=0.70,
)
diagnostics = summarize(estimator.get_belief(key))
print(estimate.risk, diagnostics.mean)
```

The exported class also provides `get_estimate(user_id)`, `get_belief(user_id)`, `reset_user(user_id, *, timestamp_s)`, and `remove_user(user_id)`. Its full configuration signature is `RANBeliefEstimator(*, delay_reference_ms, initial_belief=None, motion_levels=MOTION_LEVELS, motion_weights=MOTION_WEIGHTS, risk_mapping=_high_probability)`. The implementation lives in [ran_belief.py](../../src/estimation/ran_belief.py).

## Matrix construction and update

Use IEEE-754 binary64 for probabilities, centers, CDFs, and reductions. Internal indices are zero based and increase with burden. Edges are `e[j]=j/N` for `j=0…N`, and centers are `c[i]=(e[i]+e[i+1])/2`. Interior boundaries belong to the bin on their right. The final bin includes 1. Use row-stochastic matrices with `K[i,j]` for current bin `i` and next bin `j`. For the three motion candidates, at one second use

```text
mu[i] = c[i] + .018*m + .002*d + .004*expiry + .002*m*expiry
        - (.004 + .002*c[i])
sd = .012
F[i,j] = Phi((e[j] - mu[i]) / sd) at the interior edges
F[i,0] = 0
F[i,N] = 1
K[i,j] = F[i,j+1] - F[i,j]
```

The endpoint conventions assign clipped tails to the first and last bins. Follow the reference implementation by clamping negative roundoff and normalizing rows. With zero process noise, put unit mass in the bin of the clipped mean. The configured public coefficients are illustrative. At 300 bins the external categories use bins 0–99, 100–199 and 200–299 for `[0,1/3)`, `[1/3,2/3)` and `[2/3,1]`.

```text
on session start:
    copy the configured prior into that session's state
    publish aggregate probabilities at the initialization timestamp

on the next finalized one-second window, before the first eligible slot:
    validate session, timestamp, and provided measurements
    if required telemetry is missing:
        retain belief and risk
        advance processed timestamp, retain belief timestamp, set stale
    otherwise:
        normalize delay and take expiry directly
        build each public motion kernel K_m
        updated = sum_m weight_m * normalize(row_belief * K_m)
        retain normalize(updated) as the next internal belief
        sum and normalize the three published severity probabilities
        publish P(High), timestamps, and stale=false
    slots between published boundaries read the latest eligible output
```

The Python predictor normalizes each motion-conditional propagated vector and then the mixture. Applying one mixed kernel is algebraically equivalent in exact arithmetic. Keep normalization and evaluation order explicit when comparing tiny tails or boundary cases. Diagnostics use midpoint moments and quantiles. For details and provenance, see the [final mathematical report](HIDDEN_STATE_ESTIMATION_FINAL_REPORT.md).

## C++ fixture replay

Read [tests/fixtures/ran_belief.json](../../tests/fixtures/ran_belief.json). Use the public parameters above and initialize only bins 49, 149, 199 and 249 with masses .1, .2, .3 and .4. Apply the two raw telemetry windows in order with its 50 ms reference. Check that delay normalizes to .4 and 1.0. Compare the published probabilities in Comfortable, Mild, High order, risk, and the selected fine-bin values against the JSON using its absolute tolerance of `1e-10`. Confirm finite, nonnegative mass, unit sums, and timestamps 1 and 2. The expected risks are approximately .5647021210 and .5836183540. The fixture identifies its original Markov model provenance at `47a4b52`.

Run the existing Python fixture test from the repository root:

```powershell
python -B -m unittest discover -s tests -p test_ran_belief.py -k cpp_parity_fixture -v
```

The checked-in fixture passes in Python. Native CDF behavior, C++ parity, and native timing must be checked in Manaal's environment. The fixture tolerance is an existing test setting. Agree separately on an operational tolerance for native tails, approximations, and any 150-bin comparison.

## Decisions to agree before enabling risk in ns-3

| Decision | Needed from the team |
|---|---|
| Network unit and delay | Agree whether the unit is a packet, burst, or frame. Specify delay endpoints, clock and aggregation, sample validity, treatment of late or undelivered units, and a versioned reference in ms. |
| Expiry and delivery ratios | Agree the due-unit cohort, numerator, denominator, handling of empty windows and missing ACKs, and whether the ratios are complements. |
| Window ordering and provenance | Establish events available at close, define same-timestamp publication/slot ordering, and exclude future observations and privileged measurements. |
| User lifecycle and staleness | Agree session identity, reconnect/reset prior and timestamp, stale-risk fallback, and tolerance for consecutive missing windows. |
| Parity and budget | Agree numerical tolerances, risk-ranking error, update time and memory budgets, and expected user counts. Benchmark actual kernel builds, exact-key reuse and evictions with ns-3 telemetry before choosing between 300 and 150 bins. |

The estimator validates values, timestamp order, and lifecycle. The producer supplies trustworthy counts, timestamps, and identifiers. The application or simulator must keep actual headset motion, optical flow, burden, hidden recovery, endpoint SSQ, B5 outputs, and future inputs outside this path. Questset and the Python results do not establish native performance or human calibration.
