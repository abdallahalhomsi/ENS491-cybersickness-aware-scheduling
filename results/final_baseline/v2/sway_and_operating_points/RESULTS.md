# Questset sway and operating points

The 111-session Kennedy cohort (37 high-risk), ten saved repeats and existing v2 logistic mapping, inner tuning, Platt calibration and participant-bootstrap routines were reused. SSQ label and original predictions were preserved. R90/R80 replayed the archived thresholds.

## S1 — Still-period feasibility

Speeds come from consecutive raw first-minute poses. Both must be strictly below their session-specific 25th percentile continuously for at least one second. Gaps over 100 ms break a run. Displacement RMS uses per-run local means with elapsed-time weighting. Path per second is 3-D distance divided by still duration. Welch uses 10-second windows of uninterrupted stillness for 0.1 Hz resolution, without padding or joining fragments.

**S1 verdict: rejected.** 86/111 sessions have any qualifying still time. Retained features: none.

- horizontal_rms_m: 86/111 observed, 22.5% missing.
- vertical_rms_m: 86/111 observed, 22.5% missing.
- path_m_per_s: 86/111 observed, 22.5% missing.
- power_01_1_share: 0/111 observed, 100.0% missing.

All four fail the fixed 10% missingness screen. The three S1 rows are unavailable, so the acceptance criteria cannot be met and there is no best S1 row to carry into S5. Univariate AUC uses available cases only; values are absent when no class contrast exists.

Quiet HMD pose is a task-context proxy. These recordings do not measure center of pressure or confirm standardized stance. The feasibility result does not test the postural-instability theory directly. [Riccio and Stoffregen, 1991](https://doi.org/10.1207/s15326969eco0303_2)

| Game | High-risk label | Sessions | Sessions with stillness | Total still s | Median still s |
|---|---:|---:|---:|---:|---:|
| Beat Saber | 0 | 30 | 24 | 65.31 | 1.72 |
| Beat Saber | 1 | 1 | 1 | 1.93 | 1.93 |
| Cooking Simulator | 0 | 17 | 14 | 39.48 | 1.57 |
| Cooking Simulator | 1 | 14 | 10 | 35.12 | 1.99 |
| Forklift Simulator | 0 | 18 | 10 | 34.54 | 1.09 |
| Forklift Simulator | 1 | 16 | 12 | 37.50 | 2.29 |
| Medal of Honor | 0 | 9 | 9 | 35.03 | 3.22 |
| Medal of Honor | 1 | 6 | 6 | 21.37 | 3.82 |

## S5 — Operating points

Thresholds use only inner training-validation predictions. Test values are repeat averages. R90 and R80 denote recall targets, so observed test recall can differ. False positives and false negatives are mean session counts over repeats.

| Model | Inner recall target | Test precision | Test recall | FP | FN |
|---|---:|---:|---:|---:|---:|
| game | 95% | 45.0% | 96.8% | 43.8 | 1.2 |
| game | 90% | 44.5% | 93.2% | 43.1 | 2.5 |
| game | 85% | 44.1% | 89.5% | 42.0 | 3.9 |
| game | 80% | 43.9% | 87.3% | 41.3 | 4.7 |
| game | 75% | 43.2% | 83.8% | 40.6 | 6.0 |
| B5 | 95% | 44.7% | 94.3% | 43.2 | 2.1 |
| B5 | 90% | 46.2% | 90.0% | 38.8 | 3.7 |
| B5 | 85% | 46.5% | 85.7% | 36.5 | 5.3 |
| B5 | 80% | 46.7% | 80.3% | 33.9 | 7.3 |
| B5 | 75% | 47.7% | 76.5% | 31.1 | 8.7 |
| combined | 95% | 44.0% | 95.1% | 44.9 | 1.8 |
| combined | 90% | 44.6% | 90.8% | 41.7 | 3.4 |
| combined | 85% | 44.8% | 85.1% | 38.9 | 5.5 |
| combined | 80% | 44.7% | 80.5% | 36.9 | 7.2 |
| combined | 75% | 45.4% | 77.6% | 34.6 | 8.3 |

R90 is the scheduler default if retaining about 90% of high-risk sessions is the priority; the table shows the cost of shifting that target, and no scheduler utility was measured.

**Tier 1: combined.** R90 precision is 44.6% at 90.8% actual recall. R80 precision is 44.7% at 80.5% actual recall.

[Leaderboard and within-game confidence intervals](leaderboard.csv) · [Paired comparisons](paired_differences.csv) · [Univariate AUC](sway_univariate.csv)
