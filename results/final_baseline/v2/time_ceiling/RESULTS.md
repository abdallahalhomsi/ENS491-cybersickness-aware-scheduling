# Time-window diagnostic

Kennedy labels, saved participant folds, v2 logistic search, Platt mapping, R90/R80, and 2,000 participant-cluster draws were preserved. Each matched contrast refits both windows on the exact same participants and sessions. The available cohort includes every eligible session per window. The ≥300 s analysis imposes the length requirement before each window-specific quality screen. The common ≥300 s analysis additionally holds all session IDs fixed across every window.

Full means the last complete second shared by movement and USB capture. Pose gaps above 100 ms, jumps above 10 cm or 30°, and invalid points break the observer trace; independently initialized valid segments are pooled and at least 95% of time must be supported. M2 dose is divided by supported time. Existing exact contiguous cached doses are reused where available. v2 acceleration means, SDs and percentiles are computed on supported movement segments. Network ratios, rates and distribution statistics use the selected observation interval. The downlink peak-to-mean ratio averages complete 60-second blocks, so its maximum is never searched over a longer interval. Duration is used only for eligibility, normalization and auditing.

| Cohort | Window | Sessions | High-risk | High-risk lost vs that cohort at 60 s |
|---|---|---:|---:|---:|
| available | 60 | 111 | 37 | 0 |
| lasts_300 | 60 | 109 | 35 | 0 |
| common_300 | 60 | 109 | 35 | 0 |
| available | 120 | 111 | 37 | 0 |
| lasts_300 | 120 | 109 | 35 | 0 |
| common_300 | 120 | 109 | 35 | 0 |
| available | 180 | 111 | 37 | 0 |
| lasts_300 | 180 | 109 | 35 | 0 |
| common_300 | 180 | 109 | 35 | 0 |
| available | 300 | 109 | 35 | 2 |
| lasts_300 | 300 | 109 | 35 | 0 |
| common_300 | 300 | 109 | 35 | 0 |
| available | full | 111 | 37 | 0 |
| lasts_300 | full | 109 | 35 | 0 |
| common_300 | full | 109 | 35 | 0 |

## Comparing full session with the first minute

- available, B5, AP: -0.092 (95% CI -0.213 to +0.031).
- available, B5, AUC: -0.056 (95% CI -0.146 to +0.035).
- available, Combined LR, AP: -0.037 (95% CI -0.136 to +0.062).
- available, Combined LR, AUC: -0.031 (95% CI -0.115 to +0.051).
- lasts_300, B5, AP: -0.093 (95% CI -0.211 to +0.017).
- lasts_300, B5, AUC: -0.061 (95% CI -0.149 to +0.024).
- lasts_300, Combined LR, AP: -0.072 (95% CI -0.171 to +0.028).
- lasts_300, Combined LR, AUC: -0.060 (95% CI -0.142 to +0.018).
- common_300, B5, AP: -0.093 (95% CI -0.211 to +0.017).
- common_300, B5, AUC: -0.061 (95% CI -0.149 to +0.024).
- common_300, Combined LR, AP: -0.072 (95% CI -0.171 to +0.028).
- common_300, Combined LR, AUC: -0.060 (95% CI -0.142 to +0.018).

**No clear full-session gain under the paired rule on the common ≥300 s cohort.** This experiment does not establish that motion contains no other information or that precision has a universal ceiling. It tests these aggregate features and this logistic readout.

Review B5 for a motion-only conclusion. A Combined LR gain alone cannot identify the modality responsible. A full-session gain can reflect motion or traffic after symptom onset or near termination. Normalizing rates cannot remove informative stopping or prove that a running score would give advance warning.

[Metrics](metrics.csv) · [Paired differences](paired_differences.csv) · [Window and label counts](cohorts.csv) · [Performance plot](window_performance.svg)
