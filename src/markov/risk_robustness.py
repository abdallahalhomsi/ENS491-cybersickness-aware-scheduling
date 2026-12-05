
"""Assess whether illustrative sickness-risk decisions depend on motion prior.

Uses previously computed motion_prior_final.csv.
No new sickness model fitting or simulation is performed.

Run:
    python3 -m src.markov.risk_robustness
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/markov"
SOURCE = OUT / "motion_prior_final.csv"

# Illustrative risk thresholds, not validated clinical cutoffs.
THRESHOLDS = (0.10, 0.30, 0.50)


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(
            "Run motion_prior_sensitivity.py first."
        )

    data = pd.read_csv(SOURCE)

    required = {
        "scenario", "motion_prior", "second", "high"
    }

    if not required.issubset(data.columns):
        raise ValueError("Missing required columns")

    if data.duplicated(
        ["scenario", "motion_prior", "second"]
    ).any():
        raise ValueError("Duplicate scenario/prior/time rows")

    if not np.isfinite(data["high"]).all():
        raise ValueError("Nonfinite risk probabilities")

    if not data["high"].between(0, 1).all():
        raise ValueError("Risk outside [0, 1]")

    rows = []

    for scenario, group in data.groupby("scenario"):
        minimum = float(group["high"].min())
        maximum = float(group["high"].max())

        for threshold in THRESHOLDS:
            if minimum >= threshold:
                decision = "always_above"
            elif maximum < threshold:
                decision = "always_below"
            else:
                decision = "prior_sensitive"

            rows.append({
                "scenario": scenario,
                "threshold": threshold,
                "minimum_high_probability": minimum,
                "maximum_high_probability": maximum,
                "risk_range": maximum - minimum,
                "decision_stability": decision,
            })

    report = pd.DataFrame(rows).sort_values(
        ["scenario", "threshold"]
    )

    report.to_csv(
        OUT / "ran_risk_robustness.csv",
        index=False,
    )

    print("\n=== RAN RISK ROBUSTNESS ===")
    print(report.round(5).to_string(index=False))

    print("\nPrior-sensitive means the threshold decision")
    print("changes across the tested hypothetical priors.")
    print("Thresholds are illustrative, not clinically validated.")
    print("No scheduler outcomes are evaluated.")


if __name__ == "__main__":
    main()
