# Reproducing results/final_baseline/v2

## Inputs

These must be present in the checkout.

- **Raw Questset data:** `data/raw/Questset/{Complete data,Incomplete data}/`, containing `SSQ.csv`, `dataset_info.csv` and the per-participant `*_movement.csv` and `*_traffic.csv` files. This folder is gitignored, so copy it in from the Questset release.
- **Cached physics scores**, read rather than recomputed:
  - `results/svc_baseline/session_conflict_scores.csv`: M2 at 60 s and 180 s, plus the tracking-eligible cohorts. The 60 s M2 values are re-verified by replaying the observer.
  - `results/mathematical_baseline_development/scores.csv`: M4.
  - `results/svc_network_extension/first_minute_traffic.csv`: used only to check the recomputed network features.
  - `results/final_baseline/cache/{acceleration_60s,lin_slots_60s}.csv`: the v1 feature cache, reused for the 60 s acceleration and Lin inputs when no v2 cache exists.
- **Labels file:** `data/processed/questset_sessions_with_ssq_kennedy.csv`. It is written by `python -B -m src.data.ssq_scoring` and also checked against a fresh recomputation.
- **Plotting:** matplotlib is loaded from the vendored folder `.venv/classification_packages`, the same way `evaluate_b5_classifiers.py` loads it.

## Commands (from the repository root)

```bash
python -m unittest tests.test_ssq_scoring          # Kennedy scoring unit tests (5 tests)
python -B -m src.data.ssq_scoring                  # (re)writes the Kennedy label file
python -B src/models/final_baseline_v2.py          # full pipeline, everything in results/final_baseline/v2/
python -B src/models/final_baseline_v2.py --reuse-oof   # fast: reuse fitted fold predictions
#   options: --repeats 10 --seed 42 --bootstrap 2000 --jobs 14
#   --quick skips the Jin row (development check only; not used for any reported number)
```

**Design.**
- The main 60 s analyses (111 and 120 cohorts, second sessions) use 10 repeats (seeds 42–51) and 2000 bootstrap resamples.
- The 180 s window comparison and the SSQ cut-off sensitivity use game-only, M2, B5 and Combined LR only, with the first 5 repeats and 1000 resamples.

**Caches.**
- **Features:** per-session features are cached in `v2/cache/session_features.pkl`. Delete it to re-extract them; the 60 s acceleration and Lin inputs then come from the v1 cache, and everything else from the raw files.
- **Fold predictions:** `--reuse-oof` reads `v2/oof_predictions.csv` (with round-trip float precision) and fits only the tasks that are missing. Each task is deterministic, so this does not change any result.

## Environment used

| | |
|---|---|
| OS | Windows 11 (10.0.26300) |
| Python | 3.14.7 |
| numpy | 2.5.5 |
| pandas | 2.3.3 (pandas 2.x is required by the resampler) |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| matplotlib | 3.11.2 (vendored) |
| Git commit at run time | 8f29a8d, plus the uncommitted files listed in the hand-over |

The script sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1, and fixes every random seed: outer folds 42–51, inner folds use the repeat's seed, the bootstrap uses 42, and the SVC uses `random_state=42`. Results are independent of `--jobs` because each task is deterministic and results are gathered in a fixed order.

## Runtime (16-core machine, `--jobs 14`)

| Run | What it did | Wall time |
|---|---|---|
| Run 1 | Cold start, earlier full design: all 13 rows at 180 s including Jin, 10 repeats, 2000 resamples everywhere | 3343 s (56 min) |
| Final | `--reuse-oof` with the current design: reused 335 of 345 fitted tasks; fitted 10 new tasks (Combined LR at the 20/40 cut-offs) | 539 s (9 min) |

A cold run of the current design should be much faster than run 1, because Jin at 180 s (most of run 1's fitting time) is no longer fitted. Its time has not been measured.

## Reproducibility status

- **Done.** After the switch to the reduced 180 s/sensitivity design, the main outputs were checked against run 1's. They are byte-identical: `leaderboard_111.csv`, `leaderboard_120.csv`, `within_game.csv`, `second_session.csv`, `final_baseline_risk_scores.csv`, `selected_per_fold_confusion_R90.csv`, `folds.csv`, both label-verification files, `feature_window_audit.csv` and `pr_curves.png`. So are all 88 non-window rows of `paired_differences.csv`, and the selected model.
- **Done.** A second cold run was started and then stopped on request. Before it stopped, it had re-extracted every feature from the raw files and written `label_verification.csv`, `feature_window_audit.csv` and `folds.csv`; all three were byte-identical to run 1's.
- **Not yet done.** A full second cold run with a byte-for-byte comparison of every output (deferred on request). To do it, delete `v2/cache`, copy `v2/` elsewhere, run `python -B src/models/final_baseline_v2.py`, and compare the files.
