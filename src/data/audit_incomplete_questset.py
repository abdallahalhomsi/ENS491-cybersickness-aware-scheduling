
from pathlib import Path
from zipfile import ZipFile
import io

import pandas as pd

ARCHIVE = Path.home() / "Desktop/Grad/Questset.zip"
OUTPUT = Path("results/tables")
OUTPUT.mkdir(parents=True, exist_ok=True)

SYMPTOMS = [
    "General discomfort", "Fatigue", "Headache",
    "Eyestrain", "Difficulty focusing",
    "Increased salivation", "Nausea",
    "Difficulty concentrating", "Fullness of the head",
    "Blurred vision", "Dizziness (eyes closed)",
    "Dizziness (eyes open)", "Vertigo",
    "Stomach awareness", "Burping", "Sweating"
]

SEVERITY = {
    "None": 0,
    "Slight": 1,
    "Moderate": 2,
    "Severe": 3
}


def load_csv(z, folder, name):
    return pd.read_csv(
        io.BytesIO(z.read(f"Questset/{folder}/{name}"))
    )


def score_ssq(df):
    df = df.copy()

    for col in SYMPTOMS:
        df[col] = (
            df[col]
            .fillna("None")
            .astype(str)
            .str.strip()
            .map(SEVERITY)
        )

        if df[col].isna().any():
            raise ValueError(
                f"Unknown SSQ severity values in {col}"
            )

    df["ssq_total"] = df[SYMPTOMS].sum(axis=1) * 3.74
    return df


def build_sessions(info, ssq, cohort):
    info = info.copy()

    info["participant_id"] = (
        info["Traffic filepath"]
        .str.split("/")
        .str[0]
    )

    info["session_number"] = info["Game Speed"].map(
        {"slow": 1, "fast": 2}
    )

    # Order 1: slow game first.
    # Order 2: fast game first.
    info.loc[info["Order"] == 2, "session_number"] = (
        info.loc[
            info["Order"] == 2, "session_number"
        ].map({1: 2, 2: 1})
    )

    info["pre_questionnaire"] = (
        info["session_number"] * 2 - 1
    )
    info["post_questionnaire"] = (
        info["session_number"] * 2
    )

    if info["session_number"].isna().any():
        raise ValueError("Unknown game speed/order")

    lookup = ssq[
        ["ID", "Questionnaire number", "ssq_total"]
    ].copy()

    if lookup.duplicated(
        ["ID", "Questionnaire number"]
    ).any():
        raise ValueError("Duplicate questionnaire records")

    pre = lookup.rename(columns={
        "ID": "participant_id",
        "Questionnaire number": "pre_questionnaire",
        "ssq_total": "pre_ssq_total"
    })

    post = lookup.rename(columns={
        "ID": "participant_id",
        "Questionnaire number": "post_questionnaire",
        "ssq_total": "post_ssq_total"
    })

    info = info.merge(
        pre,
        on=["participant_id", "pre_questionnaire"],
        how="left",
        validate="many_to_one"
    )

    info = info.merge(
        post,
        on=["participant_id", "post_questionnaire"],
        how="left",
        validate="many_to_one"
    )

    info["delta_ssq_total"] = (
        info["post_ssq_total"] - info["pre_ssq_total"]
    )

    info["cohort"] = cohort
    info["has_1min"] = info["Duration (Traffic)"] >= 60
    info["has_3min"] = info["Duration (Traffic)"] >= 180
    info["has_5min"] = info["Duration (Traffic)"] >= 300

    return info


def main():
    with ZipFile(ARCHIVE) as z:
        complete = build_sessions(
            load_csv(z, "Complete data", "dataset_info.csv"),
            score_ssq(
                load_csv(z, "Complete data", "SSQ.csv")
            ),
            "complete"
        )

        incomplete = build_sessions(
            load_csv(z, "Incomplete data", "dataset_info.csv"),
            score_ssq(
                load_csv(z, "Incomplete data", "SSQ.csv")
            ),
            "incomplete"
        )

    combined = pd.concat(
        [complete, incomplete],
        ignore_index=True
    )

    columns = [
        "cohort", "participant_id", "session_number",
        "Game Name", "Duration (Traffic)",
        "pre_ssq_total", "post_ssq_total",
        "delta_ssq_total",
        "has_1min", "has_3min", "has_5min"
    ]

    combined[columns].to_csv(
        OUTPUT / "questset_complete_incomplete_ssq_audit.csv",
        index=False
    )

    print("\n=== COHORT COMPARISON ===")

    summary = combined.groupby("cohort").agg(
        participants=("participant_id", "nunique"),
        sessions=("participant_id", "size"),
        mean_duration=("Duration (Traffic)", "mean"),
        mean_pre_ssq=("pre_ssq_total", "mean"),
        mean_post_ssq=("post_ssq_total", "mean"),
        mean_delta_ssq=("delta_ssq_total", "mean"),
        median_delta_ssq=("delta_ssq_total", "median"),
        available_1min=("has_1min", "sum"),
        available_3min=("has_3min", "sum"),
        available_5min=("has_5min", "sum"),
    )

    print(summary.round(2).to_string())

    print("\n=== INCOMPLETE SESSIONS ===")
    print(
        incomplete[[
            "participant_id",
            "session_number",
            "Game Name",
            "Duration (Traffic)",
            "pre_ssq_total",
            "post_ssq_total",
            "delta_ssq_total"
        ]].round(2).to_string(index=False)
    )

    print("\n=== MISSING SSQ SCORES ===")
    print(
        combined.groupby("cohort")[
            ["pre_ssq_total", "post_ssq_total"]
        ].apply(lambda x: x.isna().sum()).to_string()
    )

    print("\nSaved audit to results/tables/")


if __name__ == "__main__":
    main()
