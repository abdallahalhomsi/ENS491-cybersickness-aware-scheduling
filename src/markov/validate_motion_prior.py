
"""Participant-separated validation of Questset motion priors.

Compares:
- One global motion-exposure prior
- A game-conditioned motion-exposure prior

The target is the session-level M2 proxy, NOT sickness.

Run:
    python3 -m src.markov.validate_motion_prior
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/markov"

SOURCE = OUT / "questset_motion_prior_sessions.csv"
M2_SOURCE = (
    ROOT
    / "results/svc_baseline/session_conflict_scores.csv"
)

KEY = ["participant_id", "session_number"]

QUANTILES = [0.2, 0.5, 0.8]
WEIGHTS = [1 / 3, 1 / 3, 1 / 3]


def estimate_prior(values):
    """Fit a discrete proxy prior using training data only."""

    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        raise ValueError("Cannot estimate an empty prior")

    levels = np.quantile(values, QUANTILES)

    return levels, np.asarray(WEIGHTS, dtype=float)


def expected_motion(levels, weights):
    """Expected exposure under the approximate prior."""
    return float(np.dot(levels, weights))


def load_data():
    data = pd.read_csv(SOURCE)

    metadata = pd.read_csv(M2_SOURCE)

    metadata = metadata.loc[
        metadata["window_s"].eq(180),
        KEY + ["game_name"],
    ]

    if metadata.duplicated(KEY).any():
        raise ValueError("Duplicate M2 session keys")

    if data.duplicated(KEY).any():
        raise ValueError("Duplicate motion-prior keys")

    # Use game identity solely as a potential predictor.
    # Do not merge sickness labels.
    if "game_name" in data.columns:
        data = data.drop(columns=["game_name"])

    data = data.merge(
        metadata,
        on=KEY,
        how="left",
        validate="one_to_one",
    )

    if data["game_name"].isna().any():
        raise ValueError("Missing game metadata")

    if data["motion_proxy"].isna().any():
        raise ValueError("Missing motion proxy")

    return data.reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    data = load_data()

    groups = data["participant_id"].to_numpy()

    cv = GroupKFold(n_splits=5)

    rows = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(data, groups=groups),
        start=1,
    ):
        train = data.iloc[train_idx].copy()
        test = data.iloc[test_idx].copy()

        if set(train.participant_id) & set(test.participant_id):
            raise AssertionError("Participant leakage")

        global_levels, global_weights = estimate_prior(
            train["motion_proxy"]
        )

        global_prediction = expected_motion(
            global_levels, global_weights
        )

        for _, session in test.iterrows():
            game_training = train.loc[
                train["game_name"].eq(
                    session["game_name"]
                )
            ]

            if len(game_training) >= 5:
                game_levels, game_weights = estimate_prior(
                    game_training["motion_proxy"]
                )

                game_prediction = expected_motion(
                    game_levels, game_weights
                )
            else:
                # Fallback when application-specific
                # training evidence is insufficient.
                game_prediction = global_prediction

            rows.append({
                "fold": fold,
                "participant_id": session["participant_id"],
                "session_number": session["session_number"],
                "game_name": session["game_name"],
                "actual_motion_proxy":
                    float(session["motion_proxy"]),
                "global_prior_prediction":
                    global_prediction,
                "game_prior_prediction":
                    game_prediction,
            })

    predictions = pd.DataFrame(rows)

    if len(predictions) != len(data):
        raise AssertionError(
            "Not every session received an OOF prediction"
        )

    if predictions.duplicated(KEY).any():
        raise AssertionError("Duplicate OOF predictions")

    predictions["global_absolute_error"] = (
        predictions["actual_motion_proxy"]
        - predictions["global_prior_prediction"]
    ).abs()

    predictions["game_absolute_error"] = (
        predictions["actual_motion_proxy"]
        - predictions["game_prior_prediction"]
    ).abs()

    predictions["improvement"] = (
        predictions["global_absolute_error"]
        - predictions["game_absolute_error"]
    )

    global_mae = mean_absolute_error(
        predictions["actual_motion_proxy"],
        predictions["global_prior_prediction"],
    )

    game_mae = mean_absolute_error(
        predictions["actual_motion_proxy"],
        predictions["game_prior_prediction"],
    )

    per_game = (
        predictions.groupby("game_name")
        .agg(
            sessions=("participant_id", "size"),
            global_mae=("global_absolute_error", "mean"),
            game_mae=("game_absolute_error", "mean"),
            mean_improvement=("improvement", "mean"),
        )
        .reset_index()
    )

    print("\n=== PARTICIPANT-SEPARATED PRIOR VALIDATION ===")
    print("Sessions:", len(predictions))
    print("Participants:", data.participant_id.nunique())
    print("Global prior MAE:", round(global_mae, 6))
    print("Game prior MAE:", round(game_mae, 6))
    print(
        "MAE improvement (positive = better):",
        round(global_mae - game_mae, 6),
    )

    print("\n=== RESULTS BY GAME ===")
    print(
        per_game.round(6).to_string(index=False)
    )

    predictions.to_csv(
        OUT / "motion_prior_grouped_oof.csv",
        index=False,
    )

    per_game.to_csv(
        OUT / "motion_prior_grouped_by_game.csv",
        index=False,
    )

    print("\nSaved grouped validation CSV files.")
    print("No SSQ labels were used.")
    print("The target is session-level motion, not sickness.")
    print("The priors were fitted only on training participants.")


if __name__ == "__main__":
    main()
