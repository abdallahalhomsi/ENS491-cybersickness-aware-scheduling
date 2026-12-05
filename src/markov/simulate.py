
"""Standalone Markov sickness simulation.

Run from repository root:

python3 -m src.markov.simulate
"""

import csv

from pathlib import Path

import numpy as np

from .dynamics import (
    DynamicsParameters,
    Exposure,
    latent_step,
)

from .transitions import (
    STATE_NAMES,
    classify_burden,
    transition_matrix,
)


RESULTS = Path(
    "results/markov"
)


def main():

    RESULTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = np.random.default_rng(42)

    params = DynamicsParameters()

    # Illustrative conditions:
    # good: net drift -0.10
    # poor: net drift +0.10

    good = Exposure()

    poor = Exposure(
        motion=1.0,
        optical_flow=1.0,
    )

    matrices = {
        "good": transition_matrix(
            good, params
        ),
        "poor": transition_matrix(
            poor, params
        ),
    }

    # Save transition matrices.

    for name, matrix in matrices.items():

        output = RESULTS / (
            f"{name}_transition_matrix.csv"
        )

        np.savetxt(
            output,
            matrix,
            delimiter=",",
            fmt="%.8f",
        )

        print(
            f"\n{name.upper()} exposure matrix"
        )

        print(
            np.array2string(
                matrix,
                precision=3,
            )
        )

    # Simulate:
    # 0-60 seconds: good exposure
    # 60-120 seconds: poor exposure
    # 120-180 seconds: good exposure

    burden = 0.5

    rows = []

    for second in range(180):

        if 60 <= second < 120:

            condition = "poor"
            exposure = poor

        else:

            condition = "good"
            exposure = good

        burden = latent_step(
            burden,
            exposure,
            params,
            rng,
        )

        state = classify_burden(
            burden
        )

        rows.append({
            "second": second + 1,
            "exposure": condition,
            "hidden_burden": burden,
            "hidden_state": state,
            "hidden_state_name": STATE_NAMES[state],
        })

    output = (
        RESULTS
        / "demo_hidden_trajectory.csv"
    )

    with output.open(
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    print(
        f"\nSaved results to {RESULTS}/"
    )

    print(
        "These are illustrative simulations, "
        "not empirically validated sickness predictions."
    )


if __name__ == "__main__":
    main()
