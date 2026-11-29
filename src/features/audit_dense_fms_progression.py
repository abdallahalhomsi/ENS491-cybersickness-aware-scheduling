
from pathlib import Path
from zipfile import ZipFile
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
    "time", "fms",
    "accel_x", "accel_y", "accel_z",
    "angular_x", "angular_y", "angular_z",
    "gender", "mssq", "age",
]


def fms_at(df, second):
    # Use the nearest valid recorded observation
    # within one second of the requested time.
    valid = df[["time", "fms"]].dropna()

    if valid.empty:
        return np.nan

    distance = (valid["time"] - second).abs()
    index = distance.idxmin()

    if distance.loc[index] > 1.0:
        return np.nan

    return float(valid.loc[index, "fms"])


def main():
    results = []

    with ZipFile(ARCHIVE) as archive:
        files = sorted(
            name for name in archive.namelist()
            if "/Dataset/" in name
            and name.lower().endswith(".csv")
        )

        for filename in files:
            name = Path(filename).name
            match = re.match(r"PA\d+", name, re.I)

            if not match:
                raise ValueError(f"Unknown participant: {name}")

            with archive.open(filename) as handle:
                df = pd.read_csv(
                    handle,
                    header=None,
                    names=COLUMNS,
                )

            df = df.iloc[:420].copy()

            for col in ["time", "fms"]:
                df[col] = pd.to_numeric(
                    df[col], errors="coerce"
                )

            # Preserve timestamps relative to recording start.
            # Do not assume every CSV begins at exactly zero.
            df["time"] -= df["time"].iloc[0]

            if (df["time"].diff().dropna() <= 0).any():
                raise ValueError(f"Invalid time order: {name}")

            fms_0 = fms_at(df, 0)
            fms_60 = fms_at(df, 60)
            fms_120 = fms_at(df, 120)
            fms_180 = fms_at(df, 180)

            results.append({
                "file": name,
                "participant_id": match.group().upper(),
                "fms_0": fms_0,
                "fms_60": fms_60,
                "fms_120": fms_120,
                "fms_180": fms_180,
                "future_change_60_120": (
                    fms_120 - fms_60
                ),
                "future_change_60_180": (
                    fms_180 - fms_60
                ),
            })

    result = pd.DataFrame(results)

    result.to_csv(
        OUT / "dense_fms_progression_audit.csv",
        index=False,
    )

    print("=== DENSE-FMS PROGRESSION AUDIT ===")
    print("Recordings:", len(result))
    print(
        "Participants:",
        result.participant_id.nunique()
    )

    print("\n=== FMS AT DIFFERENT TIMES ===")
    print(
        result[
            ["fms_0", "fms_60", "fms_120", "fms_180"]
        ].describe().round(2).to_string()
    )

    for label in [
        "future_change_60_120",
        "future_change_60_180",
    ]:
        values = result[label].dropna()

        print(f"\n=== {label.upper()} ===")
        print(values.describe().round(2).to_string())

        for threshold in [0, 2, 5]:
            count = int((values >= threshold).sum())
            print(
                f"Increase >= {threshold}: "
                f"{count}/{len(values)} "
                f"({100 * count / len(values):.1f}%)"
            )

    print("\n=== EXAMPLE RECORDINGS ===")
    print(
        result[
            [
                "file", "fms_60",
                "fms_120", "fms_180",
                "future_change_60_120",
            ]
        ].head(12).to_string(index=False)
    )

    print(
        "\nSaved: "
        "results/tables/dense_fms_progression_audit.csv"
    )


if __name__ == "__main__":
    main()
