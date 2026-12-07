
"""Compare standalone C++ Markov calculations with Python.

Run from repository root:
    python3 network/parity/check_parity.py
"""

from pathlib import Path
import csv
import io
import subprocess

import numpy as np

from src.estimation import RANBeliefEstimator


ROOT = Path(__file__).resolve().parents[2]
CPP = ROOT / "network/parity/markov_parity.cpp"
EXECUTABLE = ROOT / "network/parity/markov_parity"

TOLERANCE = 1e-10


def python_reference():
    initial = np.zeros(300, dtype=float)

    initial[49] = 0.1
    initial[149] = 0.2
    initial[199] = 0.3
    initial[249] = 0.4

    estimator = RANBeliefEstimator(
        delay_reference_ms=50.0,
        initial_belief=initial,
    )

    user = "parity-test"
    estimator.initialize_user(user, timestamp_s=0)

    windows = [
        (20.0, 0.30),
        (60.0, 0.08),
    ]

    results = []

    for second, (delay, expiry) in enumerate(
        windows, start=1
    ):
        estimate = estimator.update_user(
            user,
            timestamp_s=second,
            delay_ms=delay,
            deadline_expiry_ratio=expiry,
        )

        distribution = estimator.get_belief(user)

        results.append([
            float(estimate.comfortable),
            float(estimate.mild),
            float(estimate.high),
            float(distribution[49]),
            float(distribution[149]),
            float(distribution[199]),
            float(distribution[249]),
        ])

    return np.array(results)


def cpp_reference():
    sdk = subprocess.check_output(
        ["xcrun", "--show-sdk-path"],
        text=True,
    ).strip()

    subprocess.run(
        [
            "xcrun",
            "clang++",
            "-std=c++17",
            "-O2",
            "-stdlib=libc++",
            "-isysroot", sdk,
            "-isystem", str(Path(sdk) / "usr/include/c++/v1"),
            str(CPP),
            "-o",
            str(EXECUTABLE),
        ],
        check=True,
    )

    result = subprocess.run(
        [str(EXECUTABLE)],
        capture_output=True,
        text=True,
        check=True,
    )

    reader = csv.DictReader(
        io.StringIO(result.stdout)
    )

    rows = list(reader)

    if [int(row["step"]) for row in rows] != [1, 2]:
        raise AssertionError(
            "C++ returned unexpected time steps"
        )

    columns = [
        "comfortable",
        "mild",
        "high",
        "bin49",
        "bin149",
        "bin199",
        "bin249",
    ]

    return np.array([
        [float(row[name]) for name in columns]
        for row in rows
    ])


def main():
    python_values = python_reference()
    cpp_values = cpp_reference()

    errors = np.abs(
        python_values - cpp_values
    )

    names = [
        "comfortable",
        "mild",
        "high",
        "bin49",
        "bin149",
        "bin199",
        "bin249",
    ]

    print("\n=== PYTHON-C++ NUMERICAL PARITY ===")

    for step in range(len(python_values)):
        print(f"\nStep {step + 1}")

        for index, name in enumerate(names):
            print(
                f"{name:12s} "
                f"Python={python_values[step, index]:.12f} "
                f"C++={cpp_values[step, index]:.12f} "
                f"error={errors[step, index]:.3e}"
            )

    maximum_error = float(np.max(errors))

    print("\nMaximum absolute error:", maximum_error)
    print("Tolerance:", TOLERANCE)

    if maximum_error > TOLERANCE:
        raise AssertionError(
            "Python-C++ numerical parity FAILED"
        )

    print("\nNUMERICAL PARITY: PASSED")


if __name__ == "__main__":
    main()
