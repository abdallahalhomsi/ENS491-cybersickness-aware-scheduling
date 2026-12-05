
"""Audit which Markov variables Questset can support.

Run:
    python3 -m src.markov.audit_observability
"""

from pathlib import Path
from zipfile import ZipFile
import pandas as pd

ARCHIVE = Path.home() / "Desktop/Grad/Questset.zip"
OUT = Path("results/markov")


def columns_from_archive(z, path):
    with z.open(path) as stream:
        return list(pd.read_csv(stream, nrows=0).columns)


def main():
    if not ARCHIVE.exists():
        raise FileNotFoundError(
            f"Questset archive not found: {ARCHIVE}"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    records = []

    with ZipFile(ARCHIVE) as z:
        available = set(z.namelist())

        for cohort in ["Complete data", "Incomplete data"]:
            prefix = f"Questset/{cohort}/"

            info_path = prefix + "dataset_info.csv"
            ssq_path = prefix + "SSQ.csv"
            survey_path = prefix + "Initial survey.csv"

            with z.open(info_path) as stream:
                info = pd.read_csv(stream)

            print(f"\n=== {cohort.upper()} ===")
            print("Sessions:", len(info))
            print("Metadata:", info.columns.tolist())

            for name, path in [
                ("SSQ", ssq_path),
                ("Initial survey", survey_path),
            ]:
                if path in available:
                    print(
                        name, "columns:",
                        columns_from_archive(z, path)
                    )
                else:
                    print(name, "not found")

            for kind in ["movement", "traffic"]:
                paths = sorted(
                    p for p in available
                    if p.startswith(prefix)
                    and p.endswith(f"_{kind}.csv")
                )

                print(f"\n{kind.upper()} files:", len(paths))

                if paths:
                    print(
                        "Example columns:",
                        columns_from_archive(z, paths[0])
                    )

                records.append({
                    "cohort": cohort,
                    "type": kind,
                    "files": len(paths),
                })

    pd.DataFrame(records).to_csv(
        OUT / "questset_source_inventory.csv",
        index=False,
    )

    print("\n=== MODEL VARIABLE ASSESSMENT ===")

    variables = [
        (
            "Head motion / rotation",
            "Measured",
            "Movement positions, orientations and timestamps",
        ),
        (
            "Traffic volume / direction",
            "Measured",
            "Packet timestamps, sizes and UL/DL direction",
        ),
        (
            "Final sickness outcome",
            "Measured at endpoints",
            "Pre/post SSQ questionnaires",
        ),
        (
            "Network delay",
            "Not directly identified",
            "Packet timestamps alone do not provide latency",
        ),
        (
            "Frame drops / expiry",
            "Not directly identified",
            "Requires matching sent/received frames or simulation",
        ),
        (
            "Optical flow",
            "Not directly identified",
            "Cannot infer actual optical flow from packet size",
        ),
        (
            "Instantaneous sickness",
            "Not measured",
            "No continuous sickness-state labels",
        ),
        (
            "Individual recovery rate",
            "Not directly identified",
            "Would require additional temporal evidence",
        ),
    ]

    assessment = pd.DataFrame(
        variables,
        columns=["variable", "status", "reason"],
    )

    print(assessment.to_string(index=False))

    assessment.to_csv(
        OUT / "markov_variable_observability.csv",
        index=False,
    )

    print("\nSaved observability audit results.")


if __name__ == "__main__":
    main()
