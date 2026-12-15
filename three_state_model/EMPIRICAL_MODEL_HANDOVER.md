# ENS491 — Empirical Markov model handover

## Scope and model selection

Preserve the existing 300-bin, one-second Python/C++ model as the integration baseline. The new experiments provide two alternatives, not a validated replacement: a directly estimated three-state FMS model at 30/60/90 seconds and a fine-grid candidate with FMS-derived drift. The latter's stochastic kernel has not been calibrated as a latent physiological process.

## Evidence

Dense-FMS: 428 sessions, 86 filename grouping IDs; analysis restricted to the first 180 seconds. Five-fold ID-grouped validation prevents sessions sharing a filename ID from crossing train/test boundaries. Distinct participant identities have not been independently verified. FMS is treated as a 0–20 observed scale; empirical states are 0, 1–6 and 7–20 (not clinical cutoffs). These differ from the original model's equal-thirds latent burden states.

- Empirical model and original three-state unit tests: 21/21 passed.
- Network tilt sensitivity: 180 scenarios; zero-effect control passed. Network effects and classification thresholds remain assumptions, not fitted effects.
- Candidate normalized FMS drift: dz/dt = 0.003778226791615378 - 0.0035564495863960655 z. Net accumulation and base recovery cannot be separated from this intercept. Residual SD proxy 0.026343104206390716 is not an identified latent process noise parameter.
- Deterministic drift candidate: held-out 30/60-second RMSE 3.518188/3.917336 FMS points, versus persistence 3.968783/5.103510. The tested acceleration proxy did not improve longer-horizon forecasts.

## Final comparison (same held-out forecast origins within each horizon)

| Horizon (s) | Model | NLL | Multiclass Brier | Accuracy |
|---|---|---:|---:|---:|
| 30 | Direct empirical | 0.717883 | 0.433171 | 0.690427 |
| 30 | Candidate residual proxy | 0.833610 | 0.463608 | 0.676112 |
| 30 | Original motion prior | 1.377647 | 0.485777 | 0.704892 |
| 30 | Candidate original noise | 1.488646 | 0.520974 | 0.676112 |
| 30 | Persistence | 12.099272 | 0.700620 | 0.649690 |
| 60 | Direct empirical | 0.768367 | 0.472759 | 0.631342 |
| 60 | Candidate residual proxy | 0.841425 | 0.478580 | 0.644353 |
| 60 | Original motion prior | 1.062929 | 0.522491 | 0.671671 |
| 60 | Candidate original noise | 1.220574 | 0.527434 | 0.652865 |
| 60 | Persistence | 16.639946 | 0.963552 | 0.518224 |

30-second origins: 119597; 60-second origins: 91993. Overlapping forecast origins are dependent. These folds were used for exploratory model selection, not independent confirmation. Original motion prior comparison uses hypothetical motion and zero modeled network impairment; this is not a test of actual network effects. The direct empirical model leads in proper scores; original model leads in accuracy. Proper scores alone do not establish calibration.

## Integration contract

- Abdallah: dynamics, transition matrices, empirical evidence and parameter sensitivity.
- Rand: observation and belief filtering; Manal: network and scheduling integration.
- Existing team interfaces: `src/markov/interface.py`, `src/estimation/ran_belief.py`, `network/parity/markov_belief.hpp`. Do not change these silently.
- `three_state_model/empirical_markov.py` provides `transition_matrix(delay_ms, expiry_ratio)` and `predict_from_telemetry(belief, delay_ms, expiry_ratio)`. Beliefs are row vectors in Comfortable/Mild/High order. The model advances 60 seconds per update. Risk is the High component, not a clinically validated probability. Reject invalid telemetry; missing-window policy and aggregation require agreement with Rand and Manal before scheduler deployment. Do not apply a 60-second matrix every second or every packet. Do not convert it to a one-second matrix without validating the conversion.
- The 60-second matrix is an unconditional empirical VR exposure baseline. Moderate tilt 0, good -0.5, poor +0.5 are scenario conventions only. No network observations are available in Dense-FMS to identify these effects. Use zero-effect controls in scheduler comparisons; hold assumptions explicit. Forecasts beyond 180 seconds extrapolate stationary dynamics.
- Fine-grid candidate: 300 bins and one-second propagation are computationally compatible in principle. An explicit net drift intercept and FMS-aligned state mapping are required; do not replace original parameters or equate the severity definitions. Noise 0.012 and 0.026343104206390716 are alternative assumptions. Candidate results do not establish Python/C++ parity or actual scheduler benefit.
- Keep latent simulator states inaccessible to the scheduler. Any claimed scheduling benefit requires controlled integrated comparisons and appropriate network and fairness metrics.

## Reproduction and results

Run from repository root. Raw ZIP is local, not intended for commit.

```bash
python3 -m unittest discover -s three_state_model -p 'test_*.py' -v
python3 three_state_model/empirical_markov.py
python3 three_state_model/empirical_sensitivity.py
python3 three_state_model/calibrate_fms_dynamics.py "$HOME/Desktop/Grad/DENSE FMS/2025_Cybersickness_dataset-main.zip"
python3 three_state_model/compare_fms_fine_grid.py "$HOME/Desktop/Grad/DENSE FMS/2025_Cybersickness_dataset-main.zip"
```

See `three_state_model/validation_results/` for current results, particularly `fms_dynamics_parameters.json`, `fms_dynamics_metrics.csv`, `fine_grid_fms_comparison.csv`, `fine_grid_fms_fold_metrics.csv` and `empirical_network_sensitivity.csv`. Archived 0–10-scale experiments are obsolete and must not be mixed with corrected results.

## Pending team decisions

Confirm the final model configuration, severity mapping, telemetry aggregation/update interval, missing-window handling and cross-language parity before changing the integrated scheduler. The standalone empirical research is complete for this iteration; integrated evaluation and any claims of actual sickness mitigation remain pending.
