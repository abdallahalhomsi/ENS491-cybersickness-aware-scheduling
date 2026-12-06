# ENS491 Cybersickness-Aware Scheduling

Sabancı University ENS491 graduation project.

## RAN-only hidden-state estimator

The current integration reference predicts a one-second belief over 300 internal sickness-burden bins from completed RAN network windows. It reports Comfortable, Mild, High, and `P(High)` as scheduling risk. The first computational fallback is 150 bins, subject to native benchmarking and parity review. The early-session pipeline below documents the historical endpoint-SSQ research, including [B5](results/final_baseline/v2/B5_BASELINE.md).

- [Final research and mathematical report](paper/notes/HIDDEN_STATE_ESTIMATION_FINAL_REPORT.md)
- [Python API, telemetry contract, and C++ fixture guide](paper/notes/ESTIMATOR_INTEGRATION_GUIDE.md)
- [Comprehensive validation and results](paper/notes/HIDDEN_STATE_ESTIMATION_FINAL_REPORT.md#5-comprehensive-validation)

`src/markov/` supplies the shared dynamics and transition kernels. `src/estimation/` contains the integration estimator and separate research runners. `tests/fixtures/ran_belief.json` supplies the native parity inputs and expected outputs. `results/estimation/` contains aggregate results from synthetic experiments.

### Setup and use

From the repository root in PowerShell, use Python 3.10 or newer. The audited environment used Python 3.14. The online estimator requires NumPy and SciPy. The test suite also needs pandas and scikit-learn. Figure generation needs Matplotlib.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy scipy pandas scikit-learn matplotlib
./.venv/Scripts/Activate.ps1
```

Use the environment's Python directly if activation is unavailable. This example uses the existing illustrative fixture delay reference. The deployment reference requires team agreement.

```powershell
@'
from src.estimation import RANBeliefEstimator

estimator = RANBeliefEstimator(delay_reference_ms=50.0)
estimator.initialize_user(("u1", "s1"), timestamp_s=0)
print(estimator.update_user(
    ("u1", "s1"), timestamp_s=1, delay_ms=20.0, deadline_expiry_ratio=0.30
))
'@ | python -B -

python -B -m unittest discover -s tests -v
```

### Reproduce estimator experiments

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python -B -m src.estimation.compare_representations
python -B -m src.estimation.validate_uncertainty
python -B -m src.estimation.compare_alternatives
python -B -m src.estimation.bayesian_observation_experiment
python -B -m src.estimation.validate_comprehensive
```

These commands regenerate the corresponding outputs under `results/estimation/`, including optional figures kept outside the commit inventory. Comprehensive validation supports `--no-plots` for a CSV-only run. No raw dataset is required for the estimator tests or these synthetic experiments. The [final report](paper/notes/HIDDEN_STATE_ESTIMATION_FINAL_REPORT.md#8-reproduction-and-retained-evidence) links to the retained outputs.

## Project Goal

This project investigates whether early cybersickness risk prediction can improve network resource allocation for VR users.

The system combines:

- Early cybersickness prediction from Questset
- Human-state validation using external VR datasets
- Network simulation using ns-3 and vr-app
- Risk-aware scheduling compared with standard EDF

## Main Research Pipeline

1. Extract early-session features from Questset
2. Predict post-session cybersickness risk
3. Convert predicted sickness into a normalized risk score
4. Feed the risk score into a network scheduler
5. Compare standard EDF with risk-aware EDF

## Main Data Sources

- Questset
- VRWalking
- Dense-FMS
- MazeSick
- VR Gaming
- NeSt-VR
- BRAVR
- ns-3 vr-app

Raw datasets are not stored in this repository.

## Repository Structure

- `data/` — processed data and data documentation
- `notebooks/` — exploration and experimental notebooks
- `src/` — preprocessing, features, models, and evaluation code
- `network/` — ns-3 simulations and scheduling code
- `results/` — figures and result tables
- `literature/` — literature review notes
- `paper/` — manuscript notes and figures
