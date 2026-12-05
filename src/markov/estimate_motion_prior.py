
"""Estimate a descriptive motion prior from Questset M2 scores.

Uses only motion-derived values from the existing 180-second
sensory-conflict analysis. Does not use SSQ outcome labels.

IMPORTANT:
- This is a descriptive session-level exposure prior.
- It is not a calibrated sickness-transition model.
- Use training participants only when evaluating held-out users.
- phi(mean conflict) is NOT equal to mean(phi(conflict)).

Run:
    python3 -m src.markov.estimate_motion_prior
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = (
    ROOT
    / "results/svc_baseline/session_conflict_scores.csv"
)
OUT = ROOT / "results/markov"

WINDOW = 180
SCALE = 1.0

QUANTILES = [0.2, 0.5, 0.8]
WEIGHTS = [1 / 3, 1 / 3, 1 / 3]


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(SOURCE)

    required = {
        "participant_id",
        "session_number",
        "window_s",
        "accumulated",
        "mean_conflict",
    }

    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required M2 columns: {sorted(missing)}"
        )

    data = data.loc[
        data["window_s"].eq(WINDOW)
    ].copy()

    if data.empty:
        raise ValueError("No 180-second M2 records found")

    key = ["participant_id", "session_number"]

    if data.duplicated(key).any():
        raise ValueError("Duplicate participant/session records")

    if data[
        ["accumulated", "mean_conflict"]
    ].isna().any().any():
        raise ValueError("Missing M2 values")

    if not np.isfinite(
        data[["accumulated", "mean_conflict"]].to_numpy()
    ).all():
        raise ValueError("Nonfinite M2 values")

    if (
        data[["accumulated", "mean_conflict"]] < 0
    ).any().any():
        raise ValueError("Negative M2 values")

    # Compare the saved numerical mean against integral / duration.
    # The latter uses the nominal 180-second window, whereas the
    # actual recorded span can be slightly shorter.
    data["mean_from_integral_proxy"] = (
        data["accumulated"] / WINDOW
    )

    # Match the illustrative normalization used by
    # questset_exposure.py, applied to session mean conflict.
    #
    # IMPORTANT: phi(mean(c)) != mean(phi(c)).
    data["motion_proxy"] = (
        data["mean_conflict"]
        / (data["mean_conflict"] + SCALE)
    )

    values = data["motion_proxy"].to_numpy(dtype=float)

    if np.any((values < 0) | (values > 1)):
        raise ValueError("Invalid normalized motion values")

    levels = np.quantile(values, QUANTILES)

    prior = pd.DataFrame({
        "motion_level": levels,
        "weight": WEIGHTS,
        "quantile": QUANTILES,
        "source": "Questset_M2_session_mean_proxy",
    })

    if not np.isclose(prior["weight"].sum(), 1.0):
        raise AssertionError("Prior weights must sum to 1")

    description = data["motion_proxy"].describe(
        percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]
    )

    by_game = None

    if "game_name" in data.columns:
        by_game = (
            data.groupby("game_name")
            .agg(
                sessions=("motion_proxy", "size"),
                participants=("participant_id", "nunique"),
                mean_motion_proxy=("motion_proxy", "mean"),
                median_motion_proxy=("motion_proxy", "median"),
                min_motion_proxy=("motion_proxy", "min"),
                max_motion_proxy=("motion_proxy", "max"),
            )
            .reset_index()
        )

        by_game.to_csv(
            OUT / "questset_motion_prior_by_game.csv",
            index=False,
        )

    data[
        key + [
            "window_s",
            "mean_conflict",
            "accumulated",
            "mean_from_integral_proxy",
            "motion_proxy",
        ]
    ].to_csv(
        OUT / "questset_motion_prior_sessions.csv",
        index=False,
    )

    prior.to_csv(
        OUT / "questset_motion_prior_levels.csv",
        index=False,
    )

    print("\n=== QUESTSET MOTION DATA ===")
    print("Eligible sessions:", len(data))
    print(
        "Unique participants:",
        data["participant_id"].nunique(),
    )

    print("\n=== MOTION EXPOSURE DISTRIBUTION ===")
    print(description.round(6).to_string())

    print("\n=== EMPIRICAL THREE-LEVEL PROXY PRIOR ===")
    print(prior.round(6).to_string(index=False))

    if by_game is not None:
        print("\n=== MOTION EXPOSURE BY GAME ===")
        print(
            by_game.round(6).to_string(index=False)
        )

    print("\nSaved:")
    print(" - questset_motion_prior_sessions.csv")
    print(" - questset_motion_prior_levels.csv")

    if by_game is not None:
        print(" - questset_motion_prior_by_game.csv")

    print("\nScientific limitations:")
    print(" - M2 values are measured-motion-derived proxies.")
    print(" - The prior describes sessions, not per-second motion.")
    print(" - No sickness outcome labels were used.")
    print(" - This full-data estimate is descriptive only.")
    print(" - Held-out evaluation requires train-only prior fitting.")
    print(" - Network-to-sickness coefficients remain assumed.")


if __name__ == "__main__":
    main()
