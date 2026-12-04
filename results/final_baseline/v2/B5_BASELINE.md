# B5 hybrid research baseline

B5 is the hybrid reference for future ENS491 mathematical baseline experiments. It uses the first 60 seconds of physical headset tracking. The four inputs are acceleration mean, standard deviation, and 95th percentile, plus Irmak's accumulated gravity-conflict score (M2). The published M2 observer remains the mathematical exposure reference. B5 adds a fitted risk mapping without using game identity or network measurements.

The v2 evaluation used 111 Questset sessions, with 37 high-risk outcomes defined by Kennedy-scored post-session SSQ total greater than 30. Results are means over ten repeated five-fold participant-grouped evaluations. The pipeline uses training-fold median imputation and standardization, inner-fold tuning of L2 logistic regression, and Platt calibration with a nonnegative slope. R90 and R80 thresholds are selected on inner validation predictions. [Evaluation protocol](FINAL_BASELINE.md) · [Reproduction instructions](REPRODUCE.md)

| AP | ROC-AUC | R90 precision | R90 held-out recall | R80 precision | R80 held-out recall |
|---:|---:|---:|---:|---:|---:|
| .529 | .722 | 46.2% | 90.0% | 46.7% | 80.3% |

B5 is the research reference because its inputs are tied to physical motion, it uses four features, and it achieved the highest R90 precision in the main v2 benchmark. The v2 selection rule chose Combined LR, which had higher AP (.551) and lower R90 precision (44.6%). Paired intervals included zero for both differences. B5's within-fold-ranked AUC was .658 in Cooking and .491 in Forklift, so its pooled performance provides limited evidence of separation within every game. [Main leaderboard](leaderboard_111.csv) · [Paired comparisons](paired_differences.csv) · [Within-game results](within_game.csv)

To retrieve B5 predictions, filter the v2 out-of-fold table to `analysis = 111@60` and `model_id = B5`. Use all repeats for comparison and retain participant and session keys for any approved handoff. The generic v2 risk-score export contains Combined LR. [Out-of-fold predictions](oof_predictions.csv) · [Saved folds](folds.csv) · [Combined LR selection record](selection.csv)
