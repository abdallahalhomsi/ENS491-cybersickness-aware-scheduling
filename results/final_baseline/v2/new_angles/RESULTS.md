# Within-game feature angles

**Decision: combined.** The acceptance gate requires improvement in both within-game AUCs, one positive paired interval there, a positive paired AP or R90-precision interval, and no AUC loss on any of the three held-out games.

The v2 Kennedy cohort, 50 saved outer folds, v2 search/calibration/threshold routines and 2,000 participant draws were used. Reference probabilities were reused for grouped evaluation. Held-out games excluded every test participant from training. Game-only predicts training prevalence on unseen games. A1 standardization uses training-only population SD; zero or missing SD and unseen games yield missing values for the v2 imputer. A1 screen values are held-out transforms from repeat 1.

A2 uses the existing 6 Hz reconstruction and continuous M2 observer, splitting the dose integral at 30 seconds without resetting its state. Acceleration SD is SD of acceleration magnitude. Angular slope uses 1-second means. A3 counts upward crossings at 0.5 for each analog trigger and grip and newly set bits for button presses. A3 sums events across hands and averages both hands' angular speed. No events are inferred through gaps above 100 ms. Counts are per recorded first-minute window. Ratios use epsilon 1e-6. Zero-count denominators can make interaction ratios very large.

| Row | AP | R90 precision / recall | R80 precision / recall | Cooking AUC | Forklift AUC | Decision gates passed (within / overall / transfer) |
|---|---:|---:|---:|---:|---:|---|
| game | 0.406 | 44.5% / 93.2% | 43.9% / 87.3% | 0.500 | 0.500 | reference |
| B5 | 0.529 | 46.2% / 90.0% | 46.7% / 80.3% | 0.658 | 0.491 | reference |
| combined | 0.551 | 44.6% / 90.8% | 44.7% / 80.5% | 0.708 | 0.467 | reference |
| A1a | 0.343 | 33.2% / 88.6% | 34.8% / 78.9% | 0.522 | 0.550 | False / False / False |
| A1b | 0.402 | 33.2% / 90.3% | 33.6% / 80.3% | 0.578 | 0.552 | False / False / False |
| A1c | 0.476 | 40.4% / 89.5% | 41.3% / 78.9% | 0.594 | 0.557 | False / False / False |
| A2 | 0.359 | 32.6% / 89.2% | 33.5% / 79.7% | 0.375 | 0.459 | False / False / False |
| B5+A2 | 0.462 | 42.1% / 90.0% | 43.1% / 81.6% | 0.487 | 0.455 | False / False / False |
| Combined+A2 | 0.529 | 44.0% / 90.5% | 44.3% / 80.8% | 0.614 | 0.517 | False / False / False |
| A3 | 0.419 | 43.8% / 91.4% | 44.2% / 82.4% | 0.532 | 0.448 | False / False / True |
| Combined+A3 | 0.520 | 44.4% / 88.6% | 46.1% / 79.7% | 0.725 | 0.479 | False / False / False |
| A4 | — | — | — | — | — | no BH-screened feature |

## Univariate screen

AUC is scored in the higher-value direction. Within-game Mann–Whitney tests are two-sided; each participant contributes at most one visit within a game. BH is joint across both games and all tested features. Intervals resample participants holding extracted features fixed. A4 requires q < .05 in at least one game, limits to eight columns, and repeats screening on training data only for prediction.

No individual feature survived correction. This screen provides no clear evidence of individual-feature separation within games.

**Recommended baseline:** combined, with 44.6% precision at 90.8% actual R90 recall and 44.7% precision at 80.5% actual R80 recall.

A3 missingness by game is in [a3_missingness.csv](a3_missingness.csv). Near-zero denominators are listed in [denominator_audit.csv](denominator_audit.csv).
