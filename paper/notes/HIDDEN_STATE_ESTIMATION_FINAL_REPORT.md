# ENS491 — Final report on RAN-only hidden-state estimation

## 1. Scope and decisions

Rand's contribution provides the per-session belief estimator, its information boundary, comparative estimation research, validation, and the integration handoff. Abdallah owns the continuous stochastic sickness model, simulator truth, transition generator, and offline motion research. Manaal owns native telemetry, ns-3 scheduling and the eventual end-to-end scheduler evaluation. The professor supplied the prediction and optional observation-correction framework. The current Python reference uses deterministic, prediction-only 300-bin propagation and reports Comfortable, Mild, High and `P(High)` as scheduling risk. Keep 150 bins as the first performance fallback. The native producer, C++ parity, and empirical validation remain separate work.

## 2. Tasks mapped to assigned responsibilities

| Task | Responsibility and implementation | Finding, decision and limitation |
|---|---|---|
| 1. Core estimator | Belief estimation and RAN-only prediction. Added a per-user/session lifecycle, millisecond normalization, and persistence of all 300 bin probabilities around Abdallah's `predict_next`. [Estimator](../../src/estimation/ran_belief.py) · [Fixture](../../tests/fixtures/ran_belief.json) | Python parity and per-user behavior are tested. Delay reference and measurement provenance remain caller configuration. |
| 2. Information boundary | RAN observability and integration specification. Isolated public coefficients from offline imports. Traced `update_user → predict_next → advance_hidden_distribution → transition_kernel`. [Public parameters](../../src/markov/public_parameters.py) · [Leakage tests](../../tests/test_ran_belief.py) | Cold-start prediction works with simulator and dataset access blocked. Tests verify causal prefixes and kernel inputs. Publication timing and provenance still require the producer. |
| 3. Representations | Alternative state representations. Compared three and four midpoint models with 30/60/150/300 bins and a 600-bin reference. [Comparison](#task-3-state-representations) | Both midpoint models suppressed gradual accumulation. 300 bins gave the strongest tested integration trade-off, and 150 bins is the first fallback. The 600-bin reference still differed from 1200 bins. |
| 4. Uncertainty | Uncertainty-aware estimation. Added predictive summaries, a persistent-type mixture, a redrawn-type control, and a joint burden–motion model. [Uncertainty study](#task-4-uncertainty-aware-estimation) | In matched persistent motion, coverage rose from 79.7% to 89.9%; under independent motion the same model overcovered at 95.5%. Persistent recovery improved matched coverage modestly. Hypothetical persistence and type weights remain experimental. |
| 5. Literature | Mathematical research. Reviewed Lin's queue and Smith's Markov seed-vector and transfer considerations alongside the professor's framework. [Sources and distinctions](#6-literature-and-evidence-boundaries) · [Task 6 literature synthesis](#task-6-alternative-estimation) | Queue accumulation and seed sensitivity motivate modeling choices. Dataset-specific numerical priors and fitted transitions require project-specific evidence. |
| 6. Alternative estimation | Startup sensitivity and alternative propagation. Compared broader Comfortable and Mild-inclusive priors and forward-only particles. [Alternatives](#task-6-alternative-estimation) | Startup effects persisted through 180 seconds in some traces. Keep alternate priors for sensitivity. Particles are an independent continuous-state check. |
| 7. Bayesian investigation | Observation correction when justified. Audited candidates and tested likelihood misspecification offline. [Observation investigation](#task-7-observation-investigation) | Missing and flat likelihoods gave exact prediction equivalence. Overconfidence in a weak synthetic report cut nominal interval coverage from 90.7% to 71.1%. No deployed likelihood is supported. |
| 8. Comprehensive validation | Numerical, predictive, and computational validation. Ran heterogeneous traces with hierarchical confidence intervals and multi-user cache replay. [Comprehensive validation](#5-comprehensive-validation) | Matched results were substantially stronger than joint-shift results. Native scheduling performance and human calibration are pending. |
| 9. Documentation and integration | Consolidated the mathematics and evidence, wrote the handover, audited the workspace, and prepared an explicit Git plan. [Integration guide](ESTIMATOR_INTEGRATION_GUIDE.md) | Ready for a team-reviewed Python handoff and native fixture replay. Git publication requires approval. |

## 3. Consolidated mathematical specification

Lin's queue recurrence is reproduced separately as `Q[t] = Q[t−1] + ((R+F)s(1−k_dof*y)−Omega)/q_s`. Here `R` and `F` are normalized head rotation and weighted optical flow, `s` is the field-of-view ratio, `y` is the depth-of-field flag, `k_dof` scales that control, `Omega` is adaptation, and `q_s` is queue capacity. The implemented stochastic extension belongs to Abdallah:

```text
Z[n+1] = clip(Z[n] + dt * (g(m,f,d,e) − rho(Z[n])) + sigma0 * sqrt(dt) * ξ, 0, 1)
g(m,f,d,e) = w_m*m + w_f*f + w_d*d + w_e*e + w_me*m*e
rho(z) = rho0 + rho1*z
ξ ~ N(0, 1), independently sampled for the base dynamics
```

`Z` is normalized latent burden, `m` motion, `f` optical flow, `d` normalized delay, and `e` expiry. With time in seconds, drift is normalized burden per second and `sigma0` is burden per square root second. Online, `dt=1`, `d=min(delay_ms / delay_reference_ms,1)`, and `e` is the finalized deadline-expiry ratio. The public prediction set is `(w_m,w_f,w_d,w_e,w_me)=(.018,0,.002,.004,.002)`, `(rho0,rho1,sigma0)=(.004,.002,.012)`. These values are illustrative. The simulator may condition on true motion or hidden participant parameters. The estimator uses the public set, optical flow zero, and motion levels `(.15,.35,.55)` with weights `(.25,.50,.25)`. The current motion mixture represents independent draws across one-second windows.

For `N` bins, use edges `a_j=j/N`, centers `c_i=(a_i+a_(i+1))/2`, and integrate the Gaussian next burden from center `c_i` between destination edges. If `mu_i=c_i+dt*(g−rho(c_i))` and `s= sigma0*sqrt(dt)`, interior CDFs are `F_i(a_j)=Phi((a_j−mu_i)/s)`. Set the outer cumulative values to 0 and 1 so the first and last bins capture clipped tails. The row entries are adjacent cumulative differences, clamped for roundoff and normalized. At zero noise, use the destination bin of the clipped mean. Matrix rows are current bins and columns are destination bins. Interior edges belong to the right bin.

The nominal startup is the point mass at the grid center nearest `1/6`, and a public population PMF can replace it. With the professor's row-vector update:

```text
P_RAN(x_n) = sum_k pi[k] * K(x_n, m[k], f=0; theta_public)
b_minus[n+1] = b[n] * P_RAN(x_n)
b[n+1] = b_minus[n+1]
```

The math averages kernels. The current code averages the corresponding normalized propagated vectors. The 300-bin belief is retained between updates. Sum bins 0–99, 100–199, and 200–299 for Comfortable `[0,1/3)`, Mild `[1/3,2/3)`, and High `[2/3,1]`. Use the High mass as the scheduler-facing risk.

Rand's diagnostics report `mean=sum_i b_i c_i`, `variance=sum_i b_i(c_i−mean)^2`, SD as its square root, entropy `−sum_i b_i log(b_i)` in nats, and the .05/.50/.95 discrete quantiles from the earliest bins whose cumulative mass reaches each level. The nominal 90% predictive interval uses outer edges of the two quantile bins. For the experimental persistent-type model, advance each `b_k` separately with its type kernel and marginalize with fixed public weights. For persistent motion, advance each regime's joint burden mass with its kernel and then use the public regime transition. The two experiments extend the estimator state, while reusing the same sickness dynamics.

A future observation update would use `b_plus[i]=L_i b_minus[i]/sum_j(L_j b_minus[j])` with a causal likelihood conditional on the exposure history. A category-level likelihood is constant over all bins in that category and preserves the within-category ratios. With no informative observation, the current forecast is the prediction. The separate synthetic study does not establish a deployment likelihood. [Dynamics](../../src/markov/dynamics.py) · [Fine-grid kernel](../../src/markov/interface.py) · [Prediction](../../src/markov/ran_prediction.py) · [Diagnostics](../../src/estimation/uncertain_belief.py)

## 4. Experiments, methods, and results

### Task 3 state representations

#### Mathematical definitions

Let `z` be continuous burden in `[0, 1]`. For edges `e[0], …, e[N]`, each internal state represents its interval by the midpoint `c[i] = (e[i] + e[i+1])/2`. Internal boundaries belong to the bin on their right. The final bin includes 1.

| Representation | Edges | External mapping |
|---|---|---|
| E1, three states | `0, 1/3, 2/3, 1` | One internal state per output |
| E2, four states | `0, 1/3, 1/2, 2/3, 1` | Sum the two middle states for Mild |
| E3, fine grid | `e[j] = j/N` with `N = 30, 60, 150, 300` | Sum the lower, middle, and upper thirds |
| Numerical references | Same uniform grid with `N = 600` and selected `N = 1200` checks | Same thirds |

E2 is the project's numerical split of Mild. Its centers are `1/6, 5/12, 7/12, 5/6`.

For one second and one prior motion value `m`, the public model sets

```text
g = 0.018 m + 0.002 d + 0.004 e + 0.002 m e
mu[i] = c[i] + g − (0.004 + 0.002 c[i])
F[i](a) = Phi((a − mu[i]) / 0.012)
```

Here `d` and `e` are normalized delay and expiry. The first destination gets `F[i](e[1])`, an interior destination gets the difference at its two edges, and the last gets the upper tail. At zero noise the clipped mean selects one destination with unit mass. All matrices use current state on rows and destination state on columns. For each window,

```text
P_RAN(d, e) = sum_k w[k] K(d, e, m[k])
b[n+1] = b[n] P_RAN(d[n], e[n])
expected burden = sum_i b[i] c[i]
```

All runs use motion levels `(.15, .35, .55)`, weights `(.25, .50, .25)`, zero optical flow and the existing public parameters. The three-state and uniform-grid kernels reuse the existing generators. The four-state implementation uses the same Gaussian bin integration with its own edges. Beliefs keep their full internal state throughout a rollout. Normalization from the completed-window telemetry was upstream of this experiment. Each model received the same already-normalized `RANObservation` values.

Initialization places all probability at the center nearest the nominal burden of `1/6`, using the existing initializer for uniform grids. Both coarse models start at exactly `1/6`. The nearest uniform-grid centers differ by half a bin because `1/6` is a uniform-grid edge for every tested resolution. At 30 bins the initial error is 0.01667 and at 600 bins it is 0.000833. Floating-point tie-breaking can select either neighboring center.

#### Why the midpoint models lose accumulation

The two coarse models use the same Comfortable midpoint and upper edge. Each step starts its Comfortable probability at that midpoint again. Under these parameters a one-second mean shift is small relative to the distance to `1/3`, and the Gaussian noise scale is only 0.012. Crossing into Mild from that midpoint is therefore extremely unlikely. Splitting Mild cannot recover the progress discarded inside Comfortable. At the tested horizons both coarse models were effectively all Comfortable across all traces.

For strong lumpability, every internal bin in a source block must have the same summed transition probability into each destination block. Under moderate exposure `(d, e) = (.4, .3)`, the 600-bin motion-blind kernel's one-step High probability ranges from 0 to 0.57567 among bins inside Mild. The Mild category therefore lacks information needed for the next update. The same counterexample occurs within the upper half of Mild, so the four-state partition also fails the condition.

The uniform grids approximate clipped boundary mass by the first or last bin center before the next step. That shifts the representative value of an exact endpoint by `1/(2N)`. A smaller width also reduces within-bin midpoint approximation throughout the interior. At 30 bins the width is 0.0333, wider than the one-second process noise scale of 0.012. Under sustained poor exposure the 30-bin final mean burden was 0.9522, compared with 0.9871 at 600 bins. This difference includes both boundary and interior effects. The experiment does not isolate either contribution. Gaussian tails can also round to zero in finite precision.

#### Experimental methodology

The six principal traces use one-second updates. Good uses `(0, 0)`, poor uses `(.8, .7)`, and long mild uses `(.4, .3)`. Each principal trace runs for 180 seconds, with a 900-second long-mild rollout. The alternating trace changes between good and poor every second. Deterioration takes 18 equally spaced levels from good through poor, with 10 seconds per level. The impairment trace uses good for 60 seconds, then poor for 60 seconds, then good for 60 seconds. These exposures reuse the values and phase lengths from the existing network scenarios. A separate control sets the three network-related coefficients to zero and compares constant good and constant poor for all resolutions.

The errors are computed after each update against the motion-blind 600-bin rollout for the same trace. Means weight the six scenarios equally, then weight their seconds equally within each scenario. The three-category error is the sum of absolute errors over Comfortable, Mild, and High. The maximum High error uses every evaluated step. Ranking compares all 15 pairs of the six synthetic users at every second through 180 seconds, using the sign of the High risk difference. Values within `1e-12` are numerical ties, and a tie on only one side counts as disagreement. This measures ordering agreement with the reference and supplies no scheduler outcome.

#### Numerical results

| Bins | Mean High abs. error | Max High abs. error | Mean state L1 | Mean burden abs. error | Rank agreement |
|---:|---:|---:|---:|---:|---:|
| 3 | .351006 | .999998 | 1.418446 | .385746 | 13.59% |
| 4 | .351006 | .999998 | 1.418446 | .385746 | 13.59% |
| 30 | .051879 | .241905 | .192681 | .043393 | 96.81% |
| 60 | .006311 | .032587 | .031462 | .007085 | 99.26% |
| 150 | .001681 | .008961 | .009131 | .002251 | 99.89% |
| 300 | .000552 | .002846 | .002953 | .000738 | 100% |
| 600 | 0 | 0 | 0 | 0 | 100% |

##### Final three-category probabilities

Entries are ordered Comfortable, Mild, High and rounded to three decimals. The experiment command prints six-decimal values and final expected burden.

| Bins | Good | Poor | Alternating | Deterioration | Impairment and recovery | Long mild |
|---:|---|---|---|---|---|---|
| 3 | 1, 0, 0 | 1, 0, 0 | 1, 0, 0 | 1, 0, 0 | 1, 0, 0 | 1, 0, 0 |
| 4 | 1, 0, 0 | 1, 0, 0 | 1, 0, 0 | 1, 0, 0 | 1, 0, 0 | 1, 0, 0 |
| 30 | .299, .639, .063 | .000, .005, .995 | .005, .285, .710 | .003, .259, .737 | .028, .525, .447 | .000, .000, 1.000 |
| 60 | .200, .718, .082 | .000, .000, 1.000 | .000, .139, .861 | .000, .107, .892 | .006, .395, .598 | .000, .000, 1.000 |
| 150 | .180, .747, .073 | .000, .000, 1.000 | .000, .120, .880 | .000, .090, .909 | .004, .383, .614 | .000, .000, 1.000 |
| 300 | .176, .752, .072 | .000, .000, 1.000 | .000, .116, .883 | .000, .087, .913 | .004, .379, .618 | .000, .000, 1.000 |
| 600 | .174, .753, .072 | .000, .000, 1.000 | .000, .115, .885 | .000, .086, .914 | .003, .377, .620 | .000, .000, 1.000 |

The near-identical poor and long-mild endpoints hide earlier timing errors. For example, 30 bins reached a poor-exposure endpoint within about 0.0053 of the reference while its maximum error during that rollout was 0.2419. On the good trace alone, the 30- and 60-bin High errors stayed below 0.010 in this replay. Both can still misallocate Comfortable and Mild mass, so adequacy depends on the output and decision of interest.

In the impairment-and-recovery trace, the 600-bin High probability was 0.000007 at 60 seconds, 0.45394 at 120 seconds, and 0.61956 at 180 seconds. Removing impairment slowed accumulation while the public motion prior still supplied positive mean drift. The phase label describes network recovery. In the long mild rollout, the 600-bin High probability was 0.32452 at 120 seconds and 0.82691 at 180 seconds, while the 30-bin values were 0.20234 and 0.62229.

Aggregate errors decrease from 30 through 300 bins, but individual trace metrics need not improve monotonically. The 600-to-1200 maximum High discrepancy was 0.00105 on the impairment trace and 0.00100 on the long mild trace. Corresponding maximum three-state L1 discrepancies were 0.00305 and 0.00406. These checks establish a residual resolution effect in the 600-bin reference. They do not compare predictions with human sickness states. The zero-network-effect control gave identical trajectories under good and poor exposures at every resolution. No tested probability was negative, and kernel row sums and pre-normalization propagated mass deviated from 1 by at most about `5e-16`.

#### Computational cost and recommendation

Timings use an AMD Ryzen 7 7730U on Windows with Python 3.14, NumPy 2.5.5, SciPy 1.18.1, and one OpenBLAS thread. Build timing reports the median of seven uncached constructions at each of three representative exposures, after warm-up. Propagation timing reports the median of seven batches of 200 matrix-vector updates with an already-built kernel and includes probability renormalization. It excludes kernel construction, aggregation, telemetry, and plot generation.

| Bins | Median build (ms) | Median propagation (µs) | Kernel bytes | Belief bytes |
|---:|---:|---:|---:|---:|
| 3 | .148 | 2.38 | 72 | 24 |
| 4 | .091 | 2.41 | 128 | 32 |
| 30 | .243 | 2.67 | 7,200 | 240 |
| 60 | .370 | 3.00 | 28,800 | 480 |
| 150 | 1.203 | 5.05 | 180,000 | 1,200 |
| 300 | 6.819 | 12.39 | 720,000 | 2,400 |
| 600 | 35.279 | 34.45 | 2,880,000 | 4,800 |

Dense float64 storage is `8 N²` bytes per mixed kernel and `8 N` bytes per belief. The experiment caches up to two kernels per rollout, and the storage figures exclude temporary arrays and process overhead. Kernel construction is especially relevant when measurements vary from window to window. The Python timings do not establish a C++ integration budget.

Retain 300 bins for integration parity. If reducing cost becomes necessary, benchmark 150 bins first with Manaal and agree an error tolerance based on the scheduling decision. The 60-bin result may be sufficient where near-reference ranking matters more than probability calibration or exact timing. Escalate to a finer grid for convergence checks on new exposure regimes. The network coefficients and motion prior are illustrative. The traces test numerical behavior under that configuration, and the ranking agreement depends on this particular set of synthetic histories.

### Task 4 uncertainty-aware estimation

#### Scope and prior work

Abdallah implemented the sickness dynamics, clipped Gaussian transition kernel, and motion-blind predictor. His parameter-sensitivity experiment perturbed individual coefficients by 20%. His motion-prior experiment compared low, medium, and high prior levels, while the Questset prior study evaluated a session-level motion proxy on held-out participants. Those experiments address prior choice and sensitivity. They supply no estimate of one-second motion persistence or of a population distribution for recovery.

This task adds summaries of the existing 300-bin predictive distribution and two experiments with persistent hidden variables. It reuses the public motion levels and probabilities, the dynamics, the 300-bin transition kernel, and the existing state thresholds. The recovery perturbations and regime transition rates are hypothetical.

#### Predictive uncertainty

For burden-bin centers `c[i]` and estimated probabilities `b[i]`, the reported quantities are

```text
mean        mu = sum_i b[i] c[i]
variance    V  = sum_i b[i] (c[i] - mu)^2
std. dev.   SD = sqrt(V)
entropy     H  = -sum_{i: b[i]>0} b[i] log(b[i])
quantile    q(a) = c[min{i : cumulative_mass[i] >= a}]
```

- **Mean** is the predicted normalized burden. It can lie between two modes and may describe neither mode well.
- **Variance and standard deviation** measure spread about the mean. Standard deviation is in burden units and gives the spread a direct scale.
- **Entropy** in nats measures how dispersed the probability is across grid bins. It ignores the distance between those bins, so it answers a different question from variance. Compare entropy at the same resolution.
- **Quantiles** report the 5th, 50th, and 95th percentiles of the discrete model. The outer quantiles show the central range and the median gives a second measure of location. For continuous-truth coverage, the reported interval extends to the outer edges of the two quantile bins. Discreteness and endpoint clipping can make its nominal 90% mass conservative.

These quantities describe uncertainty over the modeled latent burden at a given time. They provide no confidence bound on estimated physiological parameters. A persistent-type mixture combines within-type predictive spread with between-type differences in conditional means.

#### Forward prediction models

Let `x[n]` be the normalized delay and deadline-expiry ratio for the completed window, `K(theta,m,x[n])` the shared one-second kernel, and `pi = (0.25, 0.50, 0.25)` the prior on motion levels `(0.15, 0.35, 0.55)`. The public baseline parameter set is `theta0`. The experimental type parameter sets change only base recovery to `0.0032, 0.0040, 0.0048` burden per second, with public type weights `w = (0.25, 0.50, 0.25)`. All models start at the same nominal baseline bin.

```text
P_k(x)           = sum_r pi[r] K(theta_k, m[r], x)

Fixed            b[n+1] = b[n] P_0(x[n])
                 where P_0 uses theta0

Redrawn type     b[n+1] = b[n] sum_k w[k] P_k(x[n])

Persistent type  b_k[n+1] = b_k[n] P_k(x[n])
                 b[n+1]   = sum_k w[k] b_k[n+1]
```

The persistent model takes a weighted sum of products of the **same type's kernels** over time. The redrawn model takes a product of weighted kernels and includes cross-type paths. They agree on the first step from a common prior and generally diverge afterward. Type weights remain fixed because this prediction-only model introduces no evidence that would update a user's type.

To test motion persistence while holding the stationary marginal fixed, use the public regime transition matrix `Q = alpha I + (1-alpha) 1 pi`, with `alpha = 0.9`. The current regime drives the next burden step, then transitions to the next regime:

```text
J[0,r]     = pi[r] b[0]
J[n+1,s]   = sum_r Q[r,s] (J[n,r] K(theta0, m[r], x[n]))
b[n+1]     = sum_s J[n+1,s]
```

Here `J[n,r]` is joint burden and regime mass. The update is a Markov prediction on the augmented state. When `alpha = 0` the joint model reduces to the independent-motion baseline at the chosen initialization. Under the stationary synthetic regime model, motion-level autocorrelation at lag `h` is `alpha^h`. Persistence can generate long runs of exposure and correlate motion with current burden even when the one-step marginal prior is identical. This makes the independent-draw assumption testable in simulation. The repository's session-level Questset prior validation does not justify a numerical regime transition rate for real users. [Särkkä and Svensson, Bayesian Filtering and Smoothing](https://doi.org/10.1017/9781108917407)

#### Validation design

One 180-second network trace uses 60 seconds of good exposure `(0,0)`, 60 seconds of poor exposure `(.8,.7)`, then 60 seconds of good exposure. Every predictor sees the same completed-window stream. All four forecast trajectories are generated before the offline evaluator draws continuous sickness trajectories with Abdallah's `latent_step`. The predictor accepts only `RANObservation` and supplies zero optical flow. Actual motion regimes, type draws, and simulated burden remain in evaluation.

Each world uses 500 independently simulated sessions with seed 491 and a separate spawned RNG stream. The fixed world uses the public baseline and independent motion. The persistent-type world samples recovery type once and uses independent motion. The persistent-motion world uses baseline recovery and a stationary regime with `alpha = 0.9`. The joint-shift world combines persistent types, increases their base recovery by 10%, and uses more persistent motion with `alpha = 0.95`. In the matched worlds, the simulator samples continuous burdens and the predictor approximates them with 300 bins. The joint shift deliberately falls outside the assumptions of all four predictors.

Scores pool all evaluated seconds and sessions in a world. The multiclass Brier score sums squared probability errors across the three classes. Log loss uses the realized class probability with a numerical floor of `1e-15` for scoring. Expected burden error is MAE between predictive mean and realized burden. Coverage is the fraction of realized burdens inside the nominal 90% interval, with mean width reported alongside it. Calibration uses ten equal-width bins. Classwise expected calibration error (ECE) weights each bin's absolute discrepancy by its forecast count, and macro ECE averages the three classwise values. High reliability curves use one observation frequency across sessions per forecast time. Within-session seconds are correlated, and the results do not use them as independent replicates for confidence intervals. [Gneiting and Raftery, Strictly Proper Scoring Rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

#### Numerical results

Selected comparisons are shown below. The CSV contains all 16 estimator–world combinations, interval widths, and both calibration metrics.

| Simulated world | Estimator | Brier | Log loss | Burden MAE | 90% coverage | Macro ECE |
|---|---|---:|---:|---:|---:|---:|
| Fixed recovery, independent motion | Fixed | .3420 | .5191 | .0831 | 88.4% | .0059 |
| Fixed recovery, independent motion | Persistent motion | .3453 | .5308 | .0831 | 95.5% | .0240 |
| Persistent recovery type | Fixed | .3410 | .5302 | .0867 | 87.5% | .0124 |
| Persistent recovery type | Redrawn type | .3410 | .5302 | .0867 | 87.5% | .0124 |
| Persistent recovery type | Persistent type | .3411 | .5282 | .0867 | 90.7% | .0113 |
| Persistent motion | Fixed | .3977 | .6343 | .1054 | 79.7% | .0354 |
| Persistent motion | Persistent motion | .3912 | .6105 | .1054 | 89.9% | .0087 |
| Joint shift | Fixed | .4539 | .8292 | .1312 | 69.8% | .0664 |
| Joint shift | Persistent type | .4485 | .7829 | .1311 | 74.1% | .0587 |
| Joint shift | Persistent motion | .4406 | .7379 | .1311 | 81.2% | .0464 |

In the matched recovery world, carrying a type through the session moved coverage toward 90% and slightly reduced log loss. Its Brier score was slightly higher in this replicate. Redrawing recovery each second gave nearly the same coverage and scores as fixed recovery. The main differences were in spread and calibration. Burden point MAE was nearly identical within each world.

In the matched motion world, the persistent-motion predictor moved coverage toward 90%, reduced Brier and log loss, and improved the calibration metrics. It was overdispersed in the fixed, independent-motion world. In the joint shift its coverage improved to 81.2%, leaving a gap to the nominal target. Mean interval widths for fixed, redrawn, persistent type, and persistent motion were respectively `.3316, .3319, .3649, .4245` on the common exposure trace.

For example, at second 120 the models predict almost the same mean and median despite differing uncertainty:

| Estimator | Mean | Variance | SD | Entropy (nats) | 5%, 50%, 95% quantiles |
|---|---:|---:|---:|---:|---|
| Fixed | .65210 | .01442 | .12007 | 4.9990 | .4550, .6517, .8517 |
| Redrawn type | .65210 | .01445 | .12019 | 5.0000 | .4550, .6517, .8517 |
| Persistent type | .65201 | .01793 | .13389 | 5.1016 | .4317, .6517, .8750 |
| Persistent motion | .65184 | .02455 | .15670 | 5.2347 | .3917, .6517, .9150 |

#### Computational overhead

Timings were measured on an AMD Ryzen 7 7730U in Windows with Python 3.14, NumPy 2.5.5, SciPy 1.18.1, and one OpenBLAS thread. Kernel timings are medians across five warmed uncached builds for each of the two exposures. Cached update and summary times are separate medians of seven batches of 200 calls. The cached update includes lookup, propagation, renormalization, and producing the marginal belief. Storage counts one cache entry and the burden belief payload, excluding array overhead, temporary buffers, and the small regime matrix. The runner keeps at most three entries per predictor.

| Estimator | Cold kernel build (ms) | Cached update (µs) | Predictive summary (µs) | Kernel payload (MB) | Belief payload (KB) |
|---|---:|---:|---:|---:|---:|
| Fixed | 6.48 | 15.94 | 74.17 | .72 | 2.4 |
| Redrawn type | 20.82 | 16.10 | 73.39 | .72 | 2.4 |
| Persistent type | 20.76 | 67.25 | 75.16 | 2.16 | 7.2 |
| Persistent motion | 7.53 | 70.88 | 74.52 | 2.16 | 7.2 |

The redrawn model stores one averaged kernel but still builds three type-specific motion mixtures on a cache miss. The motion-regime model builds three component kernels like the fixed model, then keeps all three for the joint update. These are Python measurements of a controlled implementation. Frequently changing telemetry will reduce cache reuse, and deployment overhead needs separate measurement.

#### Recommendation and limitations

Use the predictive summaries for offline diagnostics on the existing 300-bin belief. Keep the persistence models as experimental comparisons. Prioritize the persistent-motion hypothesis if temporally resolved historical motion data becomes available. Population autocorrelation and out-of-participant prediction would help select a regime model and quantify its uncertainty. The persistent-type model is worth retaining for sensitivity analysis. A production population prior would require evidence that identifies recovery variability, and personal inference would require an allowed measurement linked to type.

The replay uses one network history, one nominal startup burden, hypothetical priors, and an illustrative network-to-sickness relationship. All users receive the same network stream, so this experiment evaluates population forecasts conditional on that stream. It gives no evidence of individualized performance, human symptom calibration, or scheduler benefits. Performance differences in matched worlds are conditional on the simulated assumptions. Compare trajectories from more exposure histories and report session-level uncertainty in the follow-up validation.

### Task 6 alternative estimation

#### Startup priors

Let `D` be the existing point mass at the 300-bin center nearest 1/6. Let `U_C` and `U_M` put uniform mass over the 100 Comfortable and Mild bins, respectively.

| Prior | Definition | Initial Mild mass |
|---|---|---:|
| Baseline | `D` | 0 |
| Broad Comfortable | `U_C` | 0 |
| Some Mild | `0.8 U_C + 0.2 U_M` | 0.20 |
| Startup mixture | `0.5 D + 0.4 U_C + 0.1 U_M` | 0.10 |

The mixture assigns mass to both a nominal startup condition and a broader population assumption. It expresses startup uncertainty through a wider belief. All priors propagate with the same motion-marginalized kernel. Therefore their difference after `n` updates is `(b0_a − b0_b) P_RAN(x[0]) … P_RAN(x[n−1])`. We measured the difference directly and made no assumption about universal washout time.

#### Continuous particle prediction

Draw each hypothetical initial burden from the public startup belief. For each completed window `x = (d,e)`, independently draw each particle's motion `m` from the same public three-point prior and a standard-normal innovation `xi`. Use the existing affine drift and clipping:

```text
z'[i] = clip(z[i] + drift(z[i], Exposure(m[i], 0, d, e), theta_public)
             + noise_sd * xi[i], 0, 1)
b'[j] = count(z'[i] in bin j) / particle_count
```

Each particle remains continuous between updates. The histogram is used to publish the three existing states and Task 4 diagnostics. This is Monte Carlo propagation of the same prediction law. Each hypothesis retains equal weight across the session. Actual motion, burden, individual parameters and future windows stay outside the predictor. No likelihood or resampling enters the update.

Dense deterministic prediction costs O(N²) to apply a cached kernel and O(N²) storage per exposure. Building the mixture evaluates the component CDFs over the grid. Particle advancement is O(M) for M particles with O(M) resident burden state. The implementation bins via a search over fixed edges, costing O(M log N) to publish the grid histogram. Particles avoid a dense kernel, preserve exact clipping in their continuous state, and introduce Monte Carlo variance. For an event of probability `p`, the per-window empirical frequency has variance `p(1−p)/M` under independent particles. Close risk scores and rare High events are particularly sensitive to this sampling.

#### Method

Startup and numerical comparisons use four 180-second traces with one-second updates. The constant good, mild and poor traces use normalized conditions `(0,0), (.4,.3), (.8,.7)`. The fourth uses Task 4's 60 seconds good, 60 seconds poor, 60 seconds good. The primary numerical reference is the motion-blind 600-bin grid. Each 300-bin initial atom is split equally across its two 600-bin children to preserve the initial mean. This reference still has discretization error. Reported burden means use the histogram centers for all formulations.

The particle experiment uses 256, 1,024 and 4,096 particles, each with eight independent seeded runs per trace. Numerical errors exclude startup and average traces equally. Maximum High error is the worst window across the four traces per seed, averaged across seeds for particles. Risk rank agreement compares the sign of every trace-pair High probability difference at each second, treating gaps within `1e-12` as numerical ties. The startup experiment changes the same population prior for all four traces. The `0.01` startup comparison is a descriptive marker, with no role in scheduler decisions or scientific acceptance.

Robustness reuses Task 4's continuous simulator and scoring functions on the impairment trace. Each world has 500 sessions and reuses seed 4206. Four one-factor worlds change either startup to `0.8 U_C + 0.2 U_M`, motion weights to `(.15,.50,.35)`, base recovery from .004 to .0032, or noise from .012 to .018. Forecasts are computed before hidden trajectories are generated. The same truth sample scores all formulations within a world. The particle score is averaged over eight independently seeded forecasts. The metrics include multiclass Brier, log loss with a numerical probability floor of `1e-15`, mean-burden MAE, interval coverage and width, and the Task 4 calibration scores. The timed update includes particle histogram generation or cached grid propagation. Kernel builds are timed separately.

#### Results

The three CSVs provide all initial checkpoints and uncertainty summaries, numerical comparisons against both deterministic references, and calibration and predictive scores under every simulated world.

- [Initialization comparisons](../../results/estimation/alternative_formulations/initialization.csv)
- [Numerical errors and cost](../../results/estimation/alternative_formulations/numerical.csv)
- [Simulated prediction and robustness](../../results/estimation/alternative_formulations/robustness.csv)

##### Startup

At second 120 of the impairment trace, `P(High)` was .452, .465, .564, and .508 for the four priors in table order. At second 180 it was .618, .612, .682, and .650. The startup mixture's final mean burden remained .0185 above baseline and its standard deviation was .148 versus .136. With constant good network exposure, the Some Mild prior increased final High probability by .120 and mean burden by .0487. Constant poor exposure drove final High probabilities close to one under all four startups, even when earlier differences were substantial. Near-equal final risks under saturation therefore give little information about earlier initialization effects.

The startup mixture remained more than .01 from baseline in High probability at second 180 on the good and impairment traces. The last exceedance was second 90 on the constant-poor trace and second 174 on the constant-mild trace. Across the six pairings of the four traces, ranking agreed with baseline in 95.9% of comparisons for Broad Comfortable and 90.5% for each startup allowing Mild. A reported second of 180 means the difference persisted through the measured horizon.

##### Numerical accuracy and cost

| Model | State L1 mean | High MAE | High maximum error | Burden MAE | Rank agreement | Update (µs) | Build (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grid 300 | .000728 | .000157 | .000546 | .000064 | 100.0% | 24.2 | 9.44 |
| Grid 600 | 0 | 0 | 0 | 0 | 100.0% | 57.3 | 51.37 |
| 256 particles | .035385 | .008362 | .065458 | .004406 | 82.7% | 123.0 | — |
| 1,024 particles | .018414 | .004534 | .034756 | .002300 | 87.3% | 163.1 | — |
| 4,096 particles | .009297 | .002215 | .017359 | .001146 | 89.1% | 360.6 | — |

Errors shown are relative to 600 bins. Across particle seeds, High MAE SD declined from .00162 at 256 particles to .00052 at 4,096, while ranking agreement SD was .86 percentage points at 4,096. Near-zero probabilities and exact numerical ties contribute to the ranking result. The 4,096-particle High MAE against 300 bins was .002219. It was about 14 times the 300-to-600 High MAE.

Timings use an AMD Ryzen 7 7730U on Windows with Python 3.14, NumPy 2.5.5, SciPy 1.18.1 and one OpenBLAS thread. Update times are medians of seven batches of 180 steps with kernels already available for the grid. Build times are medians of five builds per exposure across the three normalized exposures. The 300-bin state uses 2,400 bytes plus 720,000 bytes per cached kernel. The 4,096-particle state uses 32,768 bytes and has no dense kernel. These are resident numerical array payloads, excluding temporary arrays, the returned histogram, and Python overhead. Particles may be faster than rebuilding a grid kernel every window if telemetry rarely repeats. The measured cached comparison favors deterministic propagation, and the timing results do not establish a C++ latency budget.

##### Prediction under simulated mismatch

| Truth shift | 300-bin baseline log loss | 4,096 particles log loss | 300-bin startup mixture log loss |
|---|---:|---:|---:|
| Matched | .5124 | .5127 | .5586 |
| Initial Mild | 1.3339 | 1.7528 | .7834 |
| Higher motion | .5508 | .5511 | .5454 |
| Slower recovery | .5627 | .5631 | .5503 |
| Higher noise | .6969 | .7020 | .6907 |

The Mild-compatible grid prior had 90.3% coverage and .7561 log loss under the matching startup shift. The baseline had 64.3% coverage and the startup mixture reached 83.9%. Under the nominal world, the baseline had 90.1% coverage and the mixture widened it to 95.6%, with worse Brier and log loss. A broader prior protects against some startup errors at the cost of excess spread under a narrower truth. For motion, recovery and noise shifts, the particle predictor largely inherited the same model misspecification as the grid. In the initial-Mild shift, finite particle samples can assign zero mass to rare realized classes. That magnifies the penalty under log loss even though Brier and mean-burden errors were close to the baseline.

No test involved observed human sickness. Numerical accuracy against the 600-bin grid tests approximation under one common model. Scores against continuous trajectories evaluate simulated prediction. Human validity requires separate measurement and calibration.

#### Task 7 recommendation

Carry forward deterministic prediction and the public startup-prior sensitivity cases. Investigate a candidate likelihood only if its signal is timely, genuinely RAN-observable, and adds information conditional on the exposure variables already in the transition model. Verify the correction against prediction-only and flat-likelihood controls, use participant-separated calibration and validation, and audit availability at each window boundary. Keep the particle model as a numerical check for continuous clipping or future higher-dimensional experiments.

### Task 7 observation investigation

#### Observation availability

The online interface takes a user key, a completed window timestamp, measured delay in milliseconds, deadline-expiry ratio and optional on-time delivery ratio. It normalizes delay with a public reference and uses normalized delay and expiry to construct the motion-blind transition. The producer must establish which telemetry was available when the window closed. The checked-in ns-3 examples configure link delay and, in the EDF example, simulated loss. They use packet sinks and the risk example reads static risk from JSON. The repository has no demonstrated live per-user symptom channel or verified production adapter for the one-second telemetry contract. The Python scheduler tracks simulated deadlines and misses. Simulator instrumentation can observe events unavailable to a deployed RAN. [Estimator](../../src/estimation/ran_belief.py) · [ns-3 risk example](../../network/ns3/vr-risk-scheduler.cc) · [ns-3 EDF example](../../network/ns3/vr-edf-baseline.cc) · [Python scheduler](../../network/scheduler/simulator.py)

| Candidate | Causal RAN access | Evidence and disposition |
|---|---|---|
| Delay | Local queue/service timing can be observed by a RAN with suitable timestamps. End-to-end one-way delay requires matched endpoints or feedback and clocks. A final window statistic requires completed outcomes. | Use finalized delay as a transition exposure. Its observed value supplies no new evidence when reused in the correction after conditioning on that value. |
| Deadline expiry | Local expiry can be observed if unit deadlines and terminal outcomes are known. Renderer-level frame expiry requires application semantics or feedback. | Use the agreed ratio as a transition exposure. Reusing the same expiry statistic would duplicate information. |
| Packet loss, retransmissions, or link ACK/NACK | Local drop events and link feedback can be observed, when instrumented, upon detection or report arrival. Downstream losses cannot generally be recovered from a transmit trace. | These characterize the link. Dependence on sickness after conditioning on exposure and scheduling is unestablished. No likelihood is supported. |
| On-time delivery or delivery ratio | Available for outcomes verified by deadline under agreed unit IDs, denominator, and receipt observability. Render success is a separate measurement. | The estimator validates on-time delivery for telemetry only. If it complements expiry under the same denominator, it adds no evidence. Otherwise its conditional relationship to sickness is still unknown. |
| Traffic rate, direction, queue depth, or session interruption | Local traffic counts and queues can be measured causally. A disconnect is known when detected. Its cause and eventual session length may be unavailable. | Application workloads, congestion, and scheduling can explain these signals. A symptom-related stop is a research hypothesis requiring reason labels and validation. Retrospective duration would leak future information. |
| Headset pose, acceleration, rotation, and optical flow | Require headset or application measurements. Recorded metadata or profiles do not make the real-time values visible to the RAN. | Privileged exposures. B5 consumes movement-derived features and is ineligible online, including through a precomputed risk score derived from the same session. |
| In-session symptom rating or physiological signal | Requires application or sensor feedback and an explicitly permitted, time-stamped interface. No such interface is wired in the repository. | A future candidate if incremental evidence, latency, missingness, and a validated measurement model can be established. |
| Endpoint SSQ and simulated continuous burden/state | SSQ is reported offline. The true simulated state is available inside simulation and evaluation. | Use only for appropriately scoped offline evaluation. An oracle may define a simulation upper bound. Feeding either into online inference would leak unavailable information. |

#### Data and literature

Questset contains headset movement, packet traces with timestamps, sizes and directions, and pre/post SSQ. It lacks synchronized repeated sickness labels and the paired send, receipt and deadline records needed to reconstruct the proposed delivery metrics. Packet size does not identify optical flow. Endpoint SSQ can evaluate a session-level outcome but cannot label individual seconds or establish a likelihood for RAN telemetry. The repository also has a separate dense FMS study. Its symptom ratings do not come with the matched RAN telemetry, online availability, or a validated mapping to this three-state burden model. [Questset observability audit](../../src/markov/audit_observability.py) · [Dense FMS audit](../../results/tables/dense_fms_dataset_audit.csv)

Lin's queue model motivates accumulation and adaptation. Smith fits discrete Markov transitions from repeated verbal nausea ratings in a VR roller-coaster study. Those ratings support the study's own state construction. Neither supplies a likelihood for observing a packet-network signal given an ENS491 sickness state. The forward Bayesian recursion explains how to incorporate evidence once a measurement model exists. [Lin et al.](https://doi.org/10.1109/TMC.2024.3514852) · [Smith](https://doi.org/10.1109/ACCESS.2024.3371516) · [Särkkä and Svensson](https://doi.org/10.1017/9781108917407)

#### Prediction and correction

Let `I_t` be the permitted information at time `t`, and let `x_t` be the finalized exposure window from `t` to `t+1`. With one entry per burden bin, use the existing row-vector update. If a valid measurement `o` of state at `t+1` arrives at that boundary, the correction is

```text
b_minus[i] = (b_t P_RAN(x_t))[i]
L[i] = p(o | Z[t+1] in bin i, x_t, I_t)
b_plus[i] = L[i] b_minus[i] / sum_j L[j] b_minus[j]
```

If only a severity likelihood is available, assign `L[i] = p(o | g(i), x_t, I_t)` where `g` maps bins into Comfortable, Mild and High. This assumes conditional exchangeability of the observation across burden bins within the same severity category. The correction reweights category mass and preserves the predicted relative weights of bins inside each category with positive posterior mass. Sum the resulting fine-bin probabilities for reporting and carry all 300 bins into the next prediction.

A missing measurement, under ignorable missingness, means `b_plus = b_minus`. A positive flat likelihood yields the same result. Zero likelihood for some bins removes their support. Zero marginal likelihood makes the posterior undefined and the offline helper raises an error. Any deployed fallback would need an agreed policy. Log-space normalization in the helper handles very small nonzero weights.

The observation must provide incremental state information **conditional on exposure and prior information**. If `o` is a deterministic function of `x_t`, the conditional likelihood is flat across hidden states for the observed value. A formula that assigns extra weight to High whenever delay or expiry is poor would use the exposure twice. Late arrivals need a model of which state time they measure and a causal replay policy. Retrospective correction of past forecasts would change the evaluation target. Endogenous missingness or user behavior would also need a measurement model.

#### Isolated synthetic stress test

The sole purpose of the artificial report is to compare honest and overconfident likelihoods under controlled noise. It has no corresponding deployment signal. A simulated state generates a three-category report every ten seconds. The symmetric channel has `p(report = state) = a` and assigns `(1-a)/2` to each other report. The offline replay consumes the report at its own window boundary. It uses the Task 4/6 simulator and trace, and the shared 300-bin motion-blind kernel. Using the current simulated truth to create an artificial report is confined to the offline experiment. The production estimator receives no report or likelihood.

The controls are prediction-only and a flat channel with `a=1/3`. A matched informative channel uses `a=.85`, and a matched weak channel uses `a=.50`. The incorrect model uses the same weak reports and assumes `a=.98`, isolating likelihood overconfidence from changes in input. All variants see the same network history. Each world uses 384 independent continuous trajectories with a reproducible seed. A nominal world uses the public configuration. A shifted world uses base recovery of .0032 in the simulator while prediction still uses .004.

Scoring pools seconds and sessions within a world. Brier and log loss evaluate three-category forecasts. Macro and High ECE use the Task 4 ten-bin calibration calculation. High MAE to the realized indicator measures error against events rather than distance to an unobserved posterior. For misspecification, we also compare High probabilities and same-second Kendall rank agreement against the matched weak-channel filter on the same reports. Same-second AUC across sessions measures discrimination where both High and non-High outcomes occur. In this single network trace, prediction-only forecasts have the same risk for every session at a given second. AUC awards half credit to ties. Reported entropy is over 300 bins, and nominal 90% coverage and width use the outer edges of the 5% and 95% quantile bins.

#### Results

| Simulator | Model | Brier | Log loss | Burden MAE | Macro ECE | 90% coverage | AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Nominal | Prediction-only / flat | .337 | .508 | .077 | .005 | 90.9% | .500 |
| Nominal | Informative | .159 | .266 | .052 | .006 | 91.3% | .937 |
| Nominal | Weak | .297 | .459 | .071 | .010 | 90.7% | .743 |
| Nominal | Overconfident | .440 | .791 | .090 | .104 | 71.1% | .716 |
| Slower recovery | Prediction-only / flat | .370 | .561 | .093 | .104 | 85.1% | .500 |
| Slower recovery | Informative | .163 | .272 | .055 | .022 | 89.4% | .935 |
| Slower recovery | Weak | .311 | .487 | .083 | .069 | 86.6% | .758 |
| Slower recovery | Overconfident | .396 | .728 | .092 | .099 | 72.1% | .736 |

Flat correction reproduced prediction-only summaries exactly throughout both replays. The matched informative report improved the proper scores, burden MAE, and discrimination in both worlds. Its nominal macro ECE was slightly higher than prediction-only in this sample, despite substantially narrower intervals with similar coverage. The weak matched correction gave smaller improvements in proper scores. Its nominal High Brier was .0922.

Overconfidence narrowed the nominal mean interval from .308 to .229 relative to the matched weak model and reduced mean entropy from 4.663 to 4.289 nats. At the same time coverage fell from 90.7% to 71.1% and High Brier rose from .0922 to .1313. The same weak reports produced a .111 mean absolute difference in High probability and a mean Kendall tau-b of .794 across windows with comparable risk orders. High MAE to the realized indicator changed little in the nominal setting, which illustrates why it should be interpreted alongside proper scores and calibration.

On the AMD Ryzen 7 7730U with Python 3.14 and one OpenBLAS thread, a warmed, cached 300-bin prediction took **17.7 µs** and the validated log-space correction **213 µs per report** in this prototype. These are medians of seven batches of 500 single-belief calls. They exclude kernel construction, telemetry, scoring and integration overhead. Prediction is a dense matrix multiply. The category correction is linear in grid size, with Python validation and log-space normalization contributing to the measured constant. See [full scores](../../results/estimation/bayesian_observation/scores.csv) and [timings](../../results/estimation/bayesian_observation/runtime.csv).

These results demonstrate arithmetic and behavior under two synthetic worlds. They do not establish a RAN measurement likelihood or human sickness accuracy. The single shared network trace also cannot quantify scheduling outcomes or the contribution of heterogeneous network conditions to ranking.

#### Data needed and Task 8

Continue prediction-only comprehensive validation with heterogeneous workloads, matched and mismatched simulation, session-level intervals on metrics, and a leakage audit of per-user completed windows. Keep 300/150-bin numerical checks, uncertainty summaries, and flat-correction identity as useful controls. Evaluate risk ranking under varied network histories and track stale telemetry separately.

A future observation model needs a permitted, potentially deployable signal with event and arrival timestamps, coverage and missingness records, and independent time-local sickness reference measurements synchronized to per-user network exposures and scheduling. Fit and validate a measurement model on participant-disjoint splits. Compare it against prediction-only and exposure-conditioned controls. Check incremental proper-score and calibration gains, including delay, missingness, and scheduler policy shifts. Preserve the endpoint SSQ study as a separate evaluation.

## 5. Comprehensive validation

### Configuration

For the completed one-second network window `x_t`, the estimator applies `b[t+1] = b[t] P_RAN(x_t)` using a row vector over normalized latent burden. The transition is the fixed public mixture of Abdallah's kernels at motion levels (.15, .35, .55) and weights (.25, .50, .25). The relatively dense validation replay constructs this same mixture first and caches each unique matrix within a history. Full belief vectors were compared with the unchanged public API on six four-window history prefixes, including the raw-millisecond conversion. All forecasts were assembled from the network traces before simulator truth was drawn.

The network seeds are **8101, 8102 and 8103**. Each seed spawns two independent randomized histories per condition, giving **36 distinct histories**. They cover stable low impairment, sustained moderate and severe impairment, sudden deterioration, intermittent impairment, and recovery after impairment. Durations are drawn from 90, 120, 180 and 240 seconds. The normalized delay and expiry histories vary within and across traces. Small independent offsets change every 12 seconds. The recovery scenario refers to network recovery and does not imply that sickness recovers in the same window.

For each history and world, Abdallah's `latent_step()` produces 12 continuous trajectories with independent simulator draws and deterministic seed derivation. The same set of public histories is reused across worlds. Each predictor is scored on the same sessions within a world. The matched world uses the public parameters and nominal startup. The representative shifted worlds are:

| World | Simulator-only change |
|---|---|
| Motion shift | Motion weights (.15, .50, .35), with the same support |
| Recovery variability | Equal-weight, session-persistent base recovery .0032 or .0048 versus nominal .004 |
| Higher noise | .018 rather than .012 |
| Initial Mild | Task 6's startup with .80 uniform Comfortable mass and .20 uniform Mild mass |
| Joint shift | Motion, recovery, noise, and initial Mild shifts together |

These are public experimental settings applied offline to generate controlled truth. The predictor receives neither the world's identity nor its latent draws. The comparison baseline is a fixed uniform burden distribution, selected before scoring. It has class probabilities (1/3, 1/3, 1/3), mean burden .5, and its nominal interval comes from the same bin-edge rule as the estimator.

### Metrics and statistical reliability

The numerical comparison uses a motion-blind 600-bin **approximation**. The baseline 300-bin startup atom is split equally across its 600-bin children, preserving the initial mean. The 150-bin model uses its nearest available midpoint. We report absolute High error, mean three-category L1 and burden MAE, and pairwise High ordering across concurrent histories for up to 180 shared seconds. The ranking rule treats probability differences up to `1e-12` as numerical ties. The numerical ranking agreement concerns approximation fidelity and does not measure sensitivity to simulated labels.

Against continuous simulated truth, we score multiclass Brier `sum_j (p_j - y_j)^2`, natural-log loss `-log(p_true)`, expected burden MAE and RMSE, and High binary Brier and log loss. The numerical log floor is `1e-15`. We report nominal 90% predictive coverage and width from the Task 4 bin-edge intervals. Ten-bin reliability and ECE pool available windows descriptively. The confidence intervals instead weight sessions equally, using each session's average across its own duration. For RMSE we average squared errors and then take the square root.

The 95% percentile intervals use 800 replicates with seed **8812**. Each resampling draw selects whole network histories within condition, then resamples complete sessions within the selected histories. The paired differences reuse identical selection indices for the estimator and baseline. This accounts for common histories and correlated seconds. With six histories per condition, inference is limited to the synthetic design, and the conditions table is descriptive. Reusing public histories across worlds makes cross-world differences comparisons of scenarios rather than independent trials.

### Final observability and causality audit

| Item | Estimator enforcement | Caller or integration responsibility |
|---|---|---|
| Time and completed windows | Requires consecutive integer window-end seconds and rejects duplicates, skipped timestamps and out-of-order updates. | Close each interval before publishing. Use a monotonic clock, agree ordering for events at the same boundary, and exclude late and future observations from earlier windows. Submit missing windows explicitly. |
| Delay | Validates finite nonnegative delay in milliseconds and a positive finite reference. Saturates delay/reference at 1. | Agree the delay measurement points, units, sample validity, and versioned reference. The 50 ms used in parity checks is an illustrative fixture reference. |
| Deadline and on-time ratios | Enforces range [0,1] where provided. The on-time ratio is validated and has no effect on the transition. | Define packet, burst, or frame as the unit, use a common denominator of due units where appropriate, and distinguish expiry, late delivery and missing acknowledgments. A zero denominator is missing. The estimator cannot validate underlying event counts or their provenance. |
| Missing or invalid telemetry | Missing delay or expiry holds the current belief, advances the processed window, and marks the output stale while preserving its belief timestamp. Invalid samples raise and leave the window unconsumed. | Agree the scheduler fallback and maximum acceptable staleness. Pass invalidity and completeness information faithfully. |
| Identity and causal replay | User state is separate and returned distributions are copied. Existing prefix tests verify that later windows do not alter earlier estimates. | Route using the correct live session key and agreed reset/reconnect policy. A syntactically valid update may still refer to the wrong session if the producer misroutes it. |
| Privileged inputs | The prediction path and signatures accept RAN telemetry and public model/prior configuration. Existing cold-start tests block project data, offline loaders, and simulator modules. | Never encode headset motion, acceleration, optical flow, hidden recovery, sickness, SSQ, B5, or evaluation labels in user keys, telemetry, a prior, or a custom risk mapping. Source and timing provenance remain deployment obligations. |

The new audit test uses a completed cohort of ten due units, three expired and six on time, and confirms a zero-denominator window produces a stale belief. It verifies consumer behavior. The producer's frame aggregation, actual telemetry availability, session identity, and C++ replay are still integration work.

### Results

The 36 histories contributed 6,180 one-second windows before simulation. Each world had 432 trajectory realizations and 74,160 scored trajectory-windows. Across all six worlds this gives 2,592 trajectory realizations and 444,960 scored windows on the same 36 public histories.

| Simulator world | Multiclass Brier [95% CI] | Log loss | Burden MAE | Burden RMSE | High Brier | 90% coverage [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Matched | .264 [.245, .283] | .415 | .071 | .094 | .057 | 91.0% [89.1%, 92.7%] |
| Motion shift | .272 [.252, .292] | .432 | .078 | .102 | .065 | 88.2% [86.1%, 90.5%] |
| Recovery variability | .316 [.291, .342] | .505 | .085 | .115 | .074 | 84.6% [81.7%, 87.1%] |
| Higher noise | .373 [.347, .400] | .624 | .101 | .134 | .087 | 75.3% [72.3%, 78.1%] |
| Initial Mild | .470 [.425, .512] | 1.301 | .123 | .162 | .109 | 65.9% [61.6%, 70.5%] |
| Joint shift | .569 [.518, .617] | 1.669 | .157 | .202 | .161 | 54.7% [50.5%, 59.2%] |

In the matched world, the estimator's paired multiclass Brier difference versus the uniform baseline was **−.403** (95% CI **[−.422, −.383]**). Matched interval width was .287 versus .907 for the uniform baseline. The paired coverage difference was −0.9 percentage points (95% CI [−4.5, 2.4]), consistent with similar coverage over much narrower intervals. In the joint shift, Brier remained lower than uniform (difference −.098, 95% CI [−.149, −.050]), while log loss was higher (difference +.570, 95% CI [.282, .856]). The same model can improve squared probability error and assign very small probabilities to some realized outcomes under mismatch.

Predicted intervals have the same mean width in each world because the public inputs and configuration are shared. Those intervals summarize uncertainty under the model, which explains why they miss unmodeled noise, initialization and recovery shifts. Descriptive pooled High ECE rose from .011 in the matched setting to .140 under the joint shift. By network condition, matched coverage ranged from 88.3% for intermittent impairment to 93.1% for sustained moderate impairment. Under the joint shift it ranged from 49.2% for stable low impairment to 61.3% for severe impairment. Condition-level differences are descriptive. The [figure](../../results/estimation/comprehensive_validation/belief_calibration_coverage.png) shows the first recovery history and first simulated session in each displayed world, the reliability curves, and the coverage intervals.

#### Numerical and computational evidence

| Bins | Mean High abs. error | Maximum High abs. error | Mean state L1 | Burden MAE | High ranking agreement |
|---:|---:|---:|---:|---:|---:|
| 150 | .001182 | .006617 | .007358 | .001574 | 99.80% |
| 300 | .000167 | .000551 | .000749 | .000075 | 99.95% |
| 600 | Reference | Reference | Reference | Reference | Reference |

The 1,200-window mixed-exposure checks found finite nonnegative probabilities. Kernel rows and pre-renormalization belief mass deviated from one by at most (4.45 \times 10^{-16}). Task 3's separate 1200-bin resolution comparison still found differences from 600 bins, and Task 6's continuous particle checks found higher sampling error. Here, `1,200 windows` is the rollout length. The 600-bin comparison informs the 150-bin fallback trade-off, with no deployment tolerance assumed.

| Bins | Uncached mixed build (ms) | Cached vector update (µs) | One kernel | One belief | Batch time per window at 1 / 8 / 32 users (ms) |
|---:|---:|---:|---:|---:|---:|
| 150 | 1.59 | 6.95 | 180 kB | 1.2 kB | .92 / 7.31 / 58.21 |
| 300 | 5.91 | 17.23 | 720 kB | 2.4 kB | 3.27 / 26.64 / 208.30 |

Timings are Python prototype medians on Windows with an AMD Ryzen 7 7730U, Python 3.14, NumPy 2.5.5, SciPy 1.18.1 and one OpenBLAS thread. The uncached build uses five runs at each of three exposures, and the warmed vector update uses seven batches of 200. The batch replay starts an empty 16-entry exact-key LRU on each of three repetitions across six selected windows. At one and eight users half the exposures repeated and hit. At 32 distinct users the cache evicted entries before their next use, producing zero hits under this access order. At full cache occupancy and 32 users, numerical payloads total 2.92 MB for 150 bins and 11.60 MB for 300. Payloads exclude temporary arrays and overhead. This cache is an offline test, and neither these timings nor the earlier single-user microbenchmarks establish feasibility in C++ or ns-3.

### What this validation establishes

The replay tests arithmetic, approximate numerical accuracy, and predictive behavior against a chosen family of continuous simulated worlds. Questset supports offline motion-exposure research but lacks synchronized continuous sickness ground truth. Its endpoint SSQ is a distinct outcome and cannot score the estimator second by second. Network-to-sickness effects, recovery, and the public motion distribution remain illustrative without independent measurements. Simulation calibration does not establish human calibration. `P(High)` is a probability over a model-defined state.

For Task 9, include the mathematical contract, units, missing-data behavior, scope of the evidence, outputs, and commands in the integration handoff. Agree with Manaal and Abdallah on the tracked network unit, delay reference and measurement points, expiry denominator, handling of late arrivals, boundary event order, session identifiers, reset policy, and stale-risk fallback. Share the existing deterministic fixture and verify its results in C++ before using risk in slot decisions. Benchmark in ns-3 under intended user counts and telemetry granularity, including cache misses. Keep test results and the small generated tables with the reviewed GitHub changes. Use versioned commits after review so the fixture, model configuration, and spec identify the same integration version.

## 6. Literature and evidence boundaries

- Chiao-Wen Lin, De-Nian Yang, and Wanjiun Liao, “Mobile Tile-Based 360° Video Multicast with Cybersickness Alleviation,” *IEEE Transactions on Mobile Computing*, 24(4), 3423–3440, April 2025. DOI `10.1109/TMC.2024.3514852`. The DOI reflects the earlier publication record. The queue motivates accumulation and adaptation. [Author publication list](https://homepage.iis.sinica.edu.tw/pages/dnyang/publications_en.html) · [Publisher DOI](https://doi.org/10.1109/TMC.2024.3514852)
- Shamus P. Smith, “Exploring Cybersickness Experiences via a Markov Chain Model,” *IEEE Access*, 12, 33595–33604, 2024. DOI `10.1109/ACCESS.2024.3371516`. Its minute-resolution roller-coaster ratings motivate sensitivity to initialization and transfer. Its states, seed vectors and matrices are study-specific. Smith discusses individual differences and explicitly places individual modeling outside the paper's scope. [Author publication record](https://orcid.org/0000-0001-9135-1356) · [Publisher DOI](https://doi.org/10.1109/ACCESS.2024.3371516)

Actual headset motion, true sickness, personal recovery and future observations are unavailable to the estimator. Motion priors and recovery assumptions can differ from individual users. The cold-start and causal tests establish the code's dependency boundary, while clock, telemetry and identity provenance remain caller obligations. Questset provides offline motion data and endpoint SSQ. It lacks synchronized continuous sickness ground truth and cannot validate per-second probabilities. The network coefficients remain illustrative, and available telemetry does not justify Bayesian correction. Numerical fidelity and simulation coverage do not establish human prediction accuracy.

To close those gaps, collect independently timestamped per-user network outcomes and repeated time-local symptom references with participant-disjoint evaluation, verified acquisition timing, and documented missingness. Characterize population motion dependence and recovery variation offline. Independent manipulation of network exposure would support evaluation of network effects while controlling motion. A future correction requires a genuinely observable, timely signal with incremental evidence given the exposure inputs. Native benchmarks and the parity fixture are needed before enabling scheduling decisions.

## 7. GitHub review and proposed commits

Local `main`, cached `origin/main`, and the live GitHub default branch `main` all point to `47a4b52` at audit time. The index is empty. The existing Markov-file diffs relocate shared public constants and keep offline imports out of live prediction. The core dynamics and transition functions, scheduler, raw data and historical B5 files have no contribution diff. Existing ignored local files include virtual environments, raw datasets, ZIP archives, generated baseline caches and Python bytecode. Keep those local. The exact proposed research artifacts are aggregate synthetic CSVs and compact plots. No per-session raw trajectory exports are needed.

The proposed inventory contains **38 paths**: eight for the estimator and information boundary, 27 for research code, tests, and evidence, and three for the handoff documentation. Thirteen CSVs retain distinct experimental results. Two figures show the state-representation trajectories and the comprehensive validation. The five source task notes and three optional figures remain local. A narrow credential-pattern scan found no matches in the proposed text files. It did not scan ignored local datasets.

After review, create a branch from the verified base and check each staged diff before committing. The following commands are a **proposal only**. They enumerate every candidate path. Substitute the team's approved branch name if needed.

```powershell
git status --short --branch
git diff --check
git switch -c rand/ran-belief-estimation

git add -- src/estimation/__init__.py src/estimation/ran_belief.py src/markov/public_parameters.py src/markov/ran_prediction.py src/markov/network_scenarios.py src/markov/questset_exposure.py tests/test_ran_belief.py tests/fixtures/ran_belief.json
git diff --cached --check
git diff --cached --stat
git commit -m "Implement isolated per-session RAN belief prediction"

git add -- src/estimation/compare_representations.py src/estimation/uncertain_belief.py src/estimation/validate_uncertainty.py src/estimation/alternative_belief.py src/estimation/compare_alternatives.py src/estimation/bayesian_observation_experiment.py src/estimation/validate_comprehensive.py tests/test_state_representations.py tests/test_uncertain_belief.py tests/test_alternative_belief.py tests/test_bayesian_observation_experiment.py tests/test_comprehensive_validation.py
git add -- results/estimation/state_comparison/aggregate.csv results/estimation/state_comparison/high_trajectories.png results/estimation/uncertainty/scores.csv results/estimation/uncertainty/runtime.csv
git add -- results/estimation/alternative_formulations/initialization.csv results/estimation/alternative_formulations/numerical.csv results/estimation/alternative_formulations/robustness.csv results/estimation/bayesian_observation/scores.csv results/estimation/bayesian_observation/runtime.csv
git add -- results/estimation/comprehensive_validation/belief_calibration_coverage.png results/estimation/comprehensive_validation/calibration.csv results/estimation/comprehensive_validation/conditions.csv results/estimation/comprehensive_validation/numerical.csv results/estimation/comprehensive_validation/runtime.csv results/estimation/comprehensive_validation/scores.csv
git diff --cached --check
git diff --cached --stat
git commit -m "Validate RAN estimator representations and robustness"

git add -- README.md paper/notes/HIDDEN_STATE_ESTIMATION_FINAL_REPORT.md paper/notes/ESTIMATOR_INTEGRATION_GUIDE.md
git diff --cached --check
git diff --cached --stat
git commit -m "Document estimator evidence and native integration contract"

python -B -m unittest discover -s tests -v
git status --short --branch
# With publication approval, push the reviewed branch for a pull request.
git push -u origin rand/ran-belief-estimation
```

Before staging, recheck the remote tip and workspace diff for teammate changes. A two-clone comparison or deliberate merge plan is needed if a teammate has edited the shared Markov files in the meantime. Keep all raw datasets, archives, environment files, packet captures, caches and unrelated changes outside the proposed commits. The [README](../../README.md) gives installation and experimental reproduction commands. The [integration guide](ESTIMATOR_INTEGRATION_GUIDE.md) lists the remaining team decisions, including tolerance and the runtime/approximation budget.

## 8. Reproduction and retained evidence

From the repository root in PowerShell, use the dependencies in the [README](../../README.md#setup-and-use). The following commands run the research experiments and full test suite without raw datasets.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python -B -m src.estimation.compare_representations
python -B -m src.estimation.validate_uncertainty
python -B -m src.estimation.compare_alternatives
python -B -m src.estimation.bayesian_observation_experiment
python -B -m src.estimation.validate_comprehensive
python -B -m unittest discover -s tests -v
```

The comprehensive runner supports `--no-plots` for CSV-only output. The representation and comprehensive runners also accept `--output` to direct generated files to another folder. The representation runner prints final class distributions and expected burdens. The runners regenerate the optional resolution and uncertainty figures if needed. All 51 tests passed, including the Python replay of the native parity fixture.

| Task | Retained evidence |
|---|---|
| 3, representation and resolution | [Aggregate errors and cost](../../results/estimation/state_comparison/aggregate.csv) · [High probability by trace](../../results/estimation/state_comparison/high_trajectories.png) |
| 4, uncertainty and persistence | [Scores](../../results/estimation/uncertainty/scores.csv) · [Runtime](../../results/estimation/uncertainty/runtime.csv) |
| 6, alternative estimation | [Initialization](../../results/estimation/alternative_formulations/initialization.csv) · [Numerical accuracy and cost](../../results/estimation/alternative_formulations/numerical.csv) · [Robustness](../../results/estimation/alternative_formulations/robustness.csv) |
| 7, observation stress test | [Scores](../../results/estimation/bayesian_observation/scores.csv) · [Runtime](../../results/estimation/bayesian_observation/runtime.csv) |
| 8, comprehensive validation | [Scores and confidence intervals](../../results/estimation/comprehensive_validation/scores.csv) · [Network conditions](../../results/estimation/comprehensive_validation/conditions.csv) · [Calibration](../../results/estimation/comprehensive_validation/calibration.csv) · [Numerical checks](../../results/estimation/comprehensive_validation/numerical.csv) · [Runtime and cache behavior](../../results/estimation/comprehensive_validation/runtime.csv) · [Trajectories, calibration and coverage](../../results/estimation/comprehensive_validation/belief_calibration_coverage.png) |
