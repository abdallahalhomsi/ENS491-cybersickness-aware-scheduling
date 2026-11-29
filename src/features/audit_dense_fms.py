
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import re

import numpy as np
import pandas as pd

ARCHIVE = (
    Path.home()
    / "Desktop/Grad/DENSE FMS"
    / "2025_Cybersickness_dataset-main.zip"
)

OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

COLUMNS = [
    "time",
    "fms",
    "accel_x",
    "accel_y",
    "accel_z",
    "angular_x",
    "angular_y",
    "angular_z",
    "gender",
    "mssq",
    "age",
]


def main():
    rows = []

    with ZipFile(ARCHIVE) as archive:
        files = sorted(
            f for f in archive.namelist()
            if "/Dataset/" in f
            and f.lower().endswith(".csv")
        )

        for filename in files:
            basename = Path(filename).name

            match = re.match(
                r"(PA\d+)", basename, re.I
            )

            participant = (
                match.group(1).upper()
                if match else "UNKNOWN"
            )

            with archive.open(filename) as handle:
                df = pd.read_csv(
                    handle,
                    header=None,
                    names=COLUMNS,
                )

            for col in [
                "time", "fms",
                "accel_x", "accel_y", "accel_z",
                "angular_x", "angular_y", "angular_z",
            ]:
                df[col] = pd.to_numeric(
                    df[col], errors="coerce"
                )

            # Respect the README's recommendation.
            df = df.iloc[:420].copy()

            if len(df) < 2:
                continue

            time = df["time"].to_numpy()
            fms = df["fms"].to_numpy()

            finite_fms = fms[np.isfinite(fms)]
            finite_time = time[np.isfinite(time)]

            if len(finite_fms) == 0 or len(finite_time) < 2:
                continue

            dt = np.diff(finite_time)

            rows.append({
                "file": basename,
                "participant_id": participant,
                "rows": len(df),
                "duration_seconds": (
                    finite_time[-1] - finite_time[0]
                ),
                "median_sampling_interval": (
                    np.median(dt)
                    if len(dt) else np.nan
                ),
                "fms_initial": finite_fms[0],
                "fms_final": finite_fms[-1],
                "fms_min": finite_fms.min(),
                "fms_max": finite_fms.max(),
                "fms_mean": finite_fms.mean(),
                "fms_change": (
                    finite_fms[-1] - finite_fms[0]
                ),
                "unique_fms_values": (
                    len(np.unique(finite_fms))
                ),
                "missing_fms_fraction": (
                    1 - np.isfinite(fms).mean()
                ),
                "negative_time_steps": int(
                    (dt <= 0).sum()
                ),
            })

    result = pd.DataFrame(rows)

    if result.empty:
        raise ValueError("No usable recordings found")

    result.to_csv(
        OUT / "dense_fms_dataset_audit.csv",
        index=False,
    )

    print("=== DENSE-FMS DATASET AUDIT ===")
    print("Usable recordings:", len(result))
    print(
        "Distinct participants:",
        result.participant_id.nunique()
    )

    print("\n=== RECORDING DURATION ===")
    print(
        result.duration_seconds.describe()
        .round(2).to_string()
    )

    print("\n=== SAMPLING INTERVAL ===")
    print(
        result.median_sampling_interval.describe()
        .round(4).to_string()
    )

    print("\n=== FMS RANGE ===")
    print(
        "Minimum FMS:",
        result.fms_min.min()
    )
    print(
        "Maximum FMS:",
        result.fms_max.max()
    )

    print("\n=== FMS CHANGES ===")
    print(
        "Recordings with FMS increase:",
        int((result.fms_change > 0).sum())
    )
    print(
        "Recordings with FMS decrease:",
        int((result.fms_change < 0).sum())
    )
    print(
        "Recordings with no net FMS change:",
        int((result.fms_change == 0).sum())
    )
    print(
        "Recordings with multiple FMS values:",
        int((result.unique_fms_values > 1).sum())
    )

    print("\n=== DATA QUALITY ===")
    print(
        "Recordings with non-increasing timestamps:",
        int((result.negative_time_steps > 0).sum())
    )
    print(
        "Recordings with missing FMS:",
        int((result.missing_fms_fraction > 0).sum())
    )

    print("\n=== EXAMPLE RECORDINGS ===")
    print(
        result[[
            "file",
            "duration_seconds",
            "fms_initial",
            "fms_final",
            "fms_max",
        ]].head(12).to_string(index=False)
    )

    print(
        "\nSaved: results/tables/dense_fms_dataset_audit.csv"
    )


if __name__ == "__main__":
    main()
