
"""
ENS491 — Three-State Markov Model Sensitivity Analysis

Purpose:
Examine how changes in assumed recovery and worsening
probabilities affect future discomfort predictions.

States:
0 = Comfortable
1 = Mild
2 = High

IMPORTANT:
These are simulations using provisional transition probabilities.
Results are not clinically validated sickness predictions.

Compatible with Python 3.9+.
"""

import csv
import math
from pathlib import Path

from discomfort_markov import (
    MATRICES,
    predict_next,
    validate_matrix,
)


# --------------------------------------------
# 1. Experiment configuration
# --------------------------------------------

STATES = ("Comfortable", "Mild", "High")

# Illustrative starting distribution
INITIAL_BELIEF = (0.20, 0.50, 0.30)

# Number of Markov updates to simulate
HORIZONS = (1, 3, 5, 10)

# Negative values favor recovery.
# Positive values favor worsening.
TILTS = (-1.0, -0.5, 0.0, 0.5, 1.0)

OUTPUT_FILE = (
    Path(__file__).resolve().parent
    / "sensitivity_results.csv"
)


# --------------------------------------------
# 2. Modify transition probabilities
# --------------------------------------------

def tilt_matrix(matrix, tilt):
    """
    Adjust the relative probabilities of recovery
    and worsening without breaking normalization.

    Positive tilt:
        Favors transitions toward higher discomfort.

    Negative tilt:
        Favors transitions toward lower discomfort.

    Zero tilt:
        Returns the original transition matrix.

    Existing zero-probability transitions remain zero.
    """

    modified_matrix = []

    for current_state, row in enumerate(matrix):

        weights = []

        for next_state, probability in enumerate(row):

            severity_change = (
                next_state - current_state
            )

            adjusted_weight = (
                probability
                * math.exp(tilt * severity_change)
            )

            weights.append(adjusted_weight)

        total = sum(weights)

        new_row = tuple(
            weight / total
            for weight in weights
        )

        modified_matrix.append(new_row)

    result = tuple(modified_matrix)

    validate_matrix(result)

    return result


# --------------------------------------------
# 3. Simulate multiple Markov updates
# --------------------------------------------

def evolve(initial_belief, matrix, steps):
    """
    Predict the discomfort distribution after
    a specified number of Markov updates.
    """

    belief = tuple(initial_belief)

    for _ in range(steps):

        belief = predict_next(
            belief,
            matrix
        )

    return belief


# --------------------------------------------
# 4. Run sensitivity experiments
# --------------------------------------------

def main():

    results = []

    print("\n" + "=" * 65)
    print("ENS491 — THREE-STATE SENSITIVITY ANALYSIS")
    print("=" * 65)

    print("\nInitial belief:")
    print("Comfortable = 20%")
    print("Mild        = 50%")
    print("High        = 30%")

    print("\nSensitivity parameter:")
    print("Negative tilt = greater recovery tendency")
    print("Zero tilt     = original transition matrix")
    print("Positive tilt = greater worsening tendency")

    print("\n" + "-" * 65)
    print(
        "{:<10} {:>6} {:>9} {:>9} {:>9} {:>9}".format(
            "Network",
            "Tilt",
            "Step 1",
            "Step 3",
            "Step 5",
            "Step 10"
        )
    )
    print("-" * 65)

    for network_condition in (
        "good",
        "moderate",
        "poor"
    ):

        original_matrix = MATRICES[
            network_condition
        ]

        for tilt in TILTS:

            modified_matrix = tilt_matrix(
                original_matrix,
                tilt
            )

            high_probabilities = []

            for steps in HORIZONS:

                predicted_belief = evolve(
                    INITIAL_BELIEF,
                    modified_matrix,
                    steps
                )

                p_comfortable = predicted_belief[0]
                p_mild = predicted_belief[1]
                p_high = predicted_belief[2]

                expected_severity = (
                    p_mild + 2 * p_high
                )

                high_probabilities.append(p_high)

                results.append({

                    "network_condition":
                        network_condition,

                    "tilt":
                        tilt,

                    "steps":
                        steps,

                    "p_comfortable":
                        round(p_comfortable, 9),

                    "p_mild":
                        round(p_mild, 9),

                    "p_high":
                        round(p_high, 9),

                    "expected_severity":
                        round(expected_severity, 9),
                })

            print(
                "{:<10} {:+6.1f} {:9.3f} {:9.3f} "
                "{:9.3f} {:9.3f}".format(
                    network_condition,
                    tilt,
                    *high_probabilities
                )
            )

        print("-" * 65)

    # ----------------------------------------
    # 5. Export results to CSV
    # ----------------------------------------

    fieldnames = [
        "network_condition",
        "tilt",
        "steps",
        "p_comfortable",
        "p_mild",
        "p_high",
        "expected_severity",
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(results)

    print("\nSensitivity analysis completed.")

    print(
        "Total scenario results:",
        len(results)
    )

    print(
        "Results saved to:",
        OUTPUT_FILE
    )

    print(
        "\nNote: These experiments test assumptions,"
        " not real-world prediction accuracy."
    )


if __name__ == "__main__":
    main()
