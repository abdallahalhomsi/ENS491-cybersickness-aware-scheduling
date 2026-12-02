# Final cybersickness baseline, v2 (Questset, Kennedy label)

This version supersedes `results/final_baseline/FINAL_BASELINE.md` (v1, 5 repeats, no Jin). Every number below is the mean over **10 repeated 5-fold cross-validations**. 95% CIs come from **2000 participant-bootstrap resamples** of the repeat-averaged metric. The exceptions are the 180 s window comparison (section 6) and the cut-off sensitivity (section 8), which use a reduced design: 4 models, 5 repeats and 1000 resamples. See `REPRODUCE.md` for how to rerun everything.

## 1. The label, independently verified

`label_verification.csv` (20 checks, all passed):
- **Item mapping.** The item lists in `src/data/ssq_scoring.py` match Kennedy et al. (1993) exactly: 7 items each for N, O and D, with the overlapping items counted in both subscales. The weights are 9.54, 7.58 and 13.92, and the total is (N_raw + O_raw + D_raw) × 3.74. The maximum possible total is 235.62.
- **Consistency checks.**
  - The Kennedy total is at least the legacy total for all 280 questionnaires.
  - The highest observed total is 149.6.
  - No session flips from high-risk to low-risk.
  - The stored label file equals a fresh recomputation.
  - The legacy scorer reproduces the old pipeline's labels for all 138 sessions.
- **Hand computations** for three low → high flips (`label_verification_examples.csv`):
  - group1_order1_user0 s1: legacy 7 × 3.74 = 26.18; Kennedy (6 + 1 + 2) × 3.74 = 33.66
  - group1_order1_user13 s1: legacy 6 × 3.74 = 22.44; Kennedy (6 + 1 + 2) × 3.74 = 33.66
  - group1_order1_user5 s2: legacy 7 × 3.74 = 26.18; Kennedy (3 + 7 + 2) × 3.74 = 44.88
- **Questset's own totals.** Questset publishes only the 16 item ratings, so agreement with official totals **cannot be checked**.
- **Label counts.** High-risk means Kennedy post-SSQ > 30: **37/111** sessions and **34/120** sessions (legacy scoring: 27 and 22).

## 2. Evaluation design

- **Folds.** `StratifiedGroupKFold(5)`, grouped by participant and stratified by the label, seeds 42–51 (`folds.csv`). No participant appears in more than one test fold, and train/test disjointness is asserted inside every fold.
- **Model mapping.** Every row except Jin uses median impute → standardise → logistic regression (balanced weights). C is chosen by inner grouped CV on average precision. Platt calibration is fitted on the inner out-of-fold scores, with its slope constrained to ≥ 0.
- **Thresholds.** R90 and R80 are the highest thresholds reaching recall ≥ 0.90 / 0.80 on inner training predictions. They are fixed before the test fold is seen.
- **Jin et al. (2018)** is now included (`src/models/evaluate_jin_baseline.py`, supplied by you). It keeps its own features (2 Hz pose, 14 channels, 30 s windows with a 5 s step, 84 statistics) and its own SVM (RBF SVC, balanced weights, the paper's C/gamma grid). A session's score is the mean of its window scores. Jin uses the **same folds, inner CV, Platt calibration and R90/R80 rules** as every other row. One adaptation: its hyperparameters are chosen by session-level AP in our inner CV, not by the script's window-level `GroupKFold(3)`.
- **First-60-s check** (`feature_window_audit.csv`). Acceleration, M2, network and Lin were each recomputed from raw input truncated at 60 s, and all match the cached values (max difference < 1e-13). **No feature set needed recomputing**, so network's numbers before and after are identical. M4 and Jin truncate at the window by construction (code cited in the audit). No feature uses session duration, end-of-session information or the post-SSQ. Every first-minute feature's correlation with whole-session duration is |ρ| ≤ 0.12.

## 3. Leaderboard (111 cohort, 60 s, 37 high-risk; `leaderboard_111.csv`)

| Model | AP [95% CI] | Precision @R90 [95% CI] | Recall @R90 | FP @R90 |
|---|---|---|---|---|
| Network only | 0.559 ± 0.036 [0.43, 0.69] | 0.440 [0.33, 0.55] | 0.903 | 42.5 |
| **Combined LR (acc + M2 + network)** | **0.551 ± 0.041 [0.42, 0.69]** | **0.446 [0.33, 0.56]** | 0.908 | 41.7 |
| B5 (acc + M2) | 0.529 ± 0.017 [0.40, 0.69] | **0.462** [0.34, 0.58] | 0.900 | 38.8 |
| M2 (Irmak) | 0.499 ± 0.022 [0.37, 0.66] | 0.418 [0.30, 0.53] | 0.868 | 44.8 |
| Game + B5 | 0.477 | 0.459 | 0.895 | 39.0 |
| M4 | 0.476 | 0.417 | 0.870 | 45.1 |
| **Game only** | **0.406 ± 0.015 [0.31, 0.53]** | **0.445 [0.33, 0.56]** | 0.932 | 43.1 |
| Jin et al. 2018 | 0.404 ± 0.028 [0.31, 0.54] | 0.396 [0.30, 0.49] | 0.881 | 49.7 |
| Game + acceleration | 0.394 | 0.436 | 0.884 | 42.2 |
| Acceleration only (B2) | 0.391 | 0.357 | 0.878 | 58.5 |
| Pre-SSQ only | 0.348 | 0.336 | 0.914 | 66.9 |
| Constant | 0.323 | 0.333 | 1.000 | 74.0 |
| Lin queue | 0.317 | 0.328 | 0.943 | 71.6 |

Pooled, per-fold and within-fold-ranked AUC never disagree by more than 0.05. Lin's calibration slope is negative in 80% of folds (it falls back to the training prevalence), so its first-minute signal is not usable. Jin's AP is no better than game-only's at 60 s, and its precision at R90 is significantly *below* game-only's (−0.048, 95% CI −0.085 to −0.015).

## 4. Selected baseline: **Combined LR (acceleration + M2 + network)**, which changed from v1's B5

The rule is unchanged: among models with higher precision at R90 than game-only, choose the highest AP; if two APs are within 0.02, choose the one with fewer inputs. Three models qualify: B5, Game + B5 and Combined LR. Combined LR has the highest AP (0.551). B5's AP (0.529) is 0.022 lower, just outside the 0.02 tie band, so the simpler B5 is not chosen.

**This choice is fragile.** Combined LR beats game-only's precision at R90 by only **0.001** (0.446 vs 0.445). With 5 repeats (v1) the same rule picked B5. B5 has the best precision at R90 of any model (0.462). The difference between Combined LR and B5 is not significant: AP +0.022 (95% CI −0.072 to +0.102), precision at R90 −0.016 (95% CI −0.045 to +0.013). Network features are also strongly tied to game identity (see the investigation report). Treat **B5 and Combined LR as equivalent**, with Combined LR selected by the rule.

**M2 (Irmak accumulated gravity conflict) remains the literature-based mathematical baseline.**

The frozen scores are in `final_baseline_risk_scores.csv` (calibrated out-of-fold risk, repeat 1). Per-fold R90 confusion matrices for all 50 folds are in `selected_per_fold_confusion_R90.csv` (mean per fold: TP 6.7, FP 8.3, FN 0.7, TN 6.5).

## 5. Does it beat game-only?

From `paired_differences.csv` and `within_game.csv`:
- **Ranking (AP): yes.** Combined LR minus game-only = +0.145 (95% CI +0.047 to +0.249). B5 gives +0.123 (+0.019 to +0.241).
- **Precision at R90: no.** Combined LR minus game-only = +0.002 (−0.022 to +0.026). B5 gives +0.017 (−0.013 to +0.049).
- **Within games** (within-fold-ranked AUC, where game-only = 0.5):

  | Game | Combined LR | B5 |
  |---|---|---|
  | Cooking | **0.708 (0.56 to 0.84)** | 0.658 (0.49 to 0.81) |
  | Forklift | 0.467 (0.32 to 0.60) | 0.491 (0.32 to 0.66) |

  This is real within-game signal in Cooking, and none in Forklift.

**No model reaches the target of 60–80% precision at ≥ 90% recall.** The best is 46%.

## 6. Window decision: **keep 60 s**

`window_comparison.csv` uses the 110 sessions that are eligible at both windows. One session is lost at 180 s: group1_order1_user15 s1, Cooking, Kennedy post-SSQ 7.48, low-risk, removed by a tracking-jump flag. The labels, folds and rules are the same at both windows. To save time, this comparison uses a reduced design: game-only, M2, B5 and Combined LR only, the first 5 repeats (seeds 42–46) and 1000 bootstrap resamples.

The pre-set rule was to switch to 180 s only if B5's precision at R90 improves with a CI above 0. **B5 changed by +0.006 (95% CI −0.040 to +0.050), so 60 s stays**, which also gives the earlier warning.

The other changes (180 s minus 60 s):

| Model | AP | Precision @R90 |
|---|---|---|
| B5 | −0.047 (−0.152 to +0.046) | +0.006 (−0.040 to +0.050) |
| M2 | −0.060 (−0.141 to +0.003) | +0.035 (−0.001 to +0.071) |
| Combined LR | −0.037 (−0.108 to +0.041) | +0.002 (−0.025 to +0.028) |
| Game-only | unchanged by construction | unchanged by construction |

Three more minutes of data does not improve any model. (In an earlier full-design run with 10 repeats, all rows and 2000 resamples, B5's change was +0.007, 95% CI −0.032 to +0.047: the same conclusion.)

## 7. Second sessions only (exploratory; `second_session.csv`)

There are n = 60 second sessions, 19 of them high-risk. Previous-session information exists only for these.

| Model | AP | Precision / recall @R90 | Precision / recall @R80 |
|---|---|---|---|
| Game only | 0.349 | 0.405 / 0.947 | 0.397 / 0.863 |
| Pairing / order only | 0.379 | 0.410 / 0.942 | 0.396 / 0.779 |
| B5 | 0.342 | 0.361 / 0.911 | 0.362 / 0.789 |
| Previous post-SSQ only | 0.475 | 0.405 / 0.847 | 0.491 / 0.763 |
| **B5 + previous post-SSQ** | **0.667** | **0.443 / 0.900** | 0.495 / 0.795 |

B5 + previous post-SSQ beats game-only on AP by +0.318 (95% CI +0.146 to +0.454). Its precision gain at R90 is not significant: +0.038 (−0.044 to +0.123).

**The gain holds in only one game pairing:**
- **Forklift + Medal of Honor** (n = 28, 13 high-risk): previous post-SSQ alone beats game-only on AP by +0.382 (95% CI +0.205 to +0.514) and on precision at R90 by +0.135 (+0.049 to +0.241). It also beats the pairing/order-only control.
- **Cooking + Beat Saber** (n = 32, 6 high-risk): no gain (AP −0.023, 95% CI −0.135 to +0.092).

## 8. Sensitivity (report only; `sensitivity_threshold.csv`, `sensitivity_cohort.csv`)

This uses the reduced design: game-only, M2, B5 and Combined LR, 5 repeats, 1000 resamples. It reuses the folds stratified on the > 30 label, and the > 30 row uses the first 5 repeats of the main predictions.

| Cut-off | Positives | AP: Combined / B5 / M2 / game-only | Precision @R90: Combined / B5 / M2 / game-only |
|---|---|---|---|
| > 20 | 49 | 0.582 / 0.573 / 0.571 / 0.510 | 0.519 / 0.522 / 0.524 / **0.550** |
| > 30 | 37 | 0.536 / 0.531 / 0.504 / 0.399 | 0.437 / **0.457** / 0.415 / 0.445 |
| > 40 | 30 | 0.418 / **0.457** / 0.399 / 0.307 | 0.371 / **0.396** / 0.316 / 0.359 |

At every cut-off, every motion model has a higher AP than game-only. At the R90 operating point, game-only gives the best precision at > 20, and B5 gives the best at > 30 and > 40. Combined LR's edge over B5 does not hold at > 40.

**The 120 cohort** has lower precision for every model (game-only 0.369, network 0.362), with prevalence 28% vs 33%. Network still leads on AP (0.503). The 111 cohort keeps only 15 of the 38 recorded Medal of Honor sessions (the 120 cohort has all 30 complete ones, 9 of them high-risk), so Medal of Honor results in the 111 cohort rest on 6 positives.

## 9. Limitations

- **No visual-motion data**, so M2 is a physical-motion proxy only.
- **Few positives** (37), so every CI is wide.
- **Endpoint-only SSQ.** Dropouts were labelled after shortened sessions.
- **Game confound.** Beat Saber has 1 positive, each participant group played a fixed pair of games, and network features are tied to game.
- **Medal of Honor exclusions.** The tracking rule excludes 23 of 38 Medal of Honor sessions.
- **Jin adaptation.** No visual features, and inner-CV selection at session level.
- **Selection noise.** The selection margin is 0.001.

## 10. What the final multimodal model must beat

The final model must use the same 111 cohort, 60 s window, Kennedy label, `folds.csv` (10 repeats), inner-CV-only tuning and calibration, and R90/R80 rules. It must beat, with paired-bootstrap CIs:
- **Combined LR:** AP 0.551, precision at R90 0.446
- **B5:** AP 0.529, precision at R90 0.462 (the strongest operating point)
- **Game-only:** AP 0.406, precision at R90 0.445

Within-game results should be reported for Cooking and Forklift. **Earlier legacy-label numbers are not comparable**: prevalence is higher under the Kennedy label, so precision rises for every model.

## 11. Late fusion of first-minute risk scores

The 111-session Kennedy cohort and all ten saved participant-grouped repeats were reused. G (game), H (pre-SSQ, age, VR experience and gaming experience), N (network) and M (B5) each use the v2 logistic mapping and Platt calibration. Equal probability averages and fixed L2 logistic stacks were tested for M+N, M+N+H and M+N+H+G. The stack uses unscaled probabilities and reports log-odds coefficients. Each inner validation fold was excluded from source fitting, calibration and stack training. R90 and R80 were set on the fused inner validation predictions. The participant bootstrap uses 2,000 draws.

**Keep Combined LR.** The M+N and M+N+H averages improved grouped AP versus Combined LR by 0.036 [0.007, 0.058] and 0.035 [0.006, 0.057], respectively. Their R90 precision was 45.2% and 45.5%, at 90.5% and 91.6% recall. Their paired R90 precision intervals included zero. Both scored 0.446 AUC on held-out Forklift versus 0.471 for Combined LR. M+N also lost AUC on held-out Cooking. No fusion met both decision gates, requiring no AUC loss in each of the three held-out games. Game-only gave a constant training-prevalence score on each unseen game (AUC 0.500). Participant exclusion leaves only one Beat Saber training session for held-out Cooking and three Medal of Honor sessions for held-out Forklift.

[Leaderboard and within-game intervals](late_fusion/late_fusion_leaderboard.csv) · [Single sources](late_fusion/single_source.csv) · [Held-out games](late_fusion/logo.csv) · [Stacking coefficients](late_fusion/stacking_weights.csv) · [Paired differences](late_fusion/paired_differences_fusion.csv)

Reproduce with `python -B src/models/late_fusion_baseline.py --jobs 8` from the repository root.
