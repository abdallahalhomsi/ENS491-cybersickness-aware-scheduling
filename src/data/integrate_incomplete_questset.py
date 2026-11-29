
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from shutil import copyfileobj

import numpy as np
import pandas as pd

from src.data import audit_incomplete_questset as audit
from src.features import build_second_generation_features as builder


ARCHIVE = Path.home() / "Desktop/Grad/Questset.zip"

ORIGINAL = Path(
    "data/processed/questset_second_generation_features.csv"
)

OUTPUT = Path(
    "data/processed/questset_expanded_features.csv"
)

AUDIT_OUTPUT = Path(
    "results/tables/questset_incomplete_window_coverage.csv"
)

KEYS = ["participant_id", "session_number", "window"]

WINDOWS = {
    "1min": 60,
    "3min": 180,
    "5min": 300,
}


def load_incomplete_metadata(z):
    info = audit.load_csv(
        z, "Incomplete data", "dataset_info.csv"
    )

    ssq = audit.score_ssq(
        audit.load_csv(
            z, "Incomplete data", "SSQ.csv"
        )
    )

    metadata = audit.build_sessions(
        info, ssq, "incomplete"
    )

    metadata = metadata.rename(columns={
        "Group": "group",
        "Order": "order",
        "User": "user",
        "Game Speed": "game_speed",
        "Game Name": "game_name",
        "Traffic filepath": "traffic_filepath",
        "Movement filepath": "movement_filepath",
        "Duration (Traffic)": "traffic_duration",
        "Duration (Movement)": "movement_duration",
        "N Samples (Traffic)": "traffic_samples",
        "N Samples (Movement)": "movement_samples",
    })

    survey_path = (
        "Questset/Incomplete data/Initial survey.csv"
    )

    if survey_path in z.namelist():
        with z.open(survey_path) as handle:
            survey = pd.read_csv(handle)

        survey = survey.rename(columns={
            "ID": "participant_id",
            "Age": "age",
            "Gender": "gender",
            "Previous VR experience (1-5)": "vr_experience",
            "Previous general gaming experience (1-5)":
                "gaming_experience",
        })

        wanted = [
            "participant_id", "age", "gender",
            "vr_experience", "gaming_experience"
        ]

        missing = set(wanted) - set(survey.columns)

        if missing:
            raise ValueError(
                f"Missing survey columns: {missing}"
            )

        if survey.participant_id.duplicated().any():
            raise ValueError("Duplicate survey participant IDs")

        metadata = metadata.merge(
            survey[wanted],
            on="participant_id",
            how="left",
            validate="many_to_one",
        )
    else:
        print("WARNING: Incomplete initial survey not found")
        print("Participant context will be missing")

        for column in [
            "age", "gender",
            "vr_experience", "gaming_experience"
        ]:
            metadata[column] = np.nan

    if len(metadata) != 20:
        raise ValueError(
            f"Expected 20 sessions, got {len(metadata)}"
        )

    if metadata.duplicated([
        "participant_id", "session_number"
    ]).any():
        raise ValueError("Duplicate incomplete sessions")

    return metadata


def check_window(times, seconds):
    times = np.asarray(times, dtype=float)
    times = times[np.isfinite(times)]

    if len(times) < 2:
        return False, 0.0

    times = np.sort(times)

    if times[0] > 0.5:
        return False, 0.0

    # A nominally long recording must actually
    # reach the prediction cutoff.
    if times[-1] < seconds:
        return False, 0.0

    segment = times[
        (times >= 0) & (times < seconds)
    ]

    if len(segment) < 2:
        return False, 0.0

    occupied = np.unique(
        np.floor(segment).astype(int)
    )

    coverage = len(occupied) / seconds

    # At least 95% of one-second bins must
    # contain movement observations.
    eligible = coverage >= 0.95

    return bool(eligible), float(coverage)


def extract_and_audit(z, metadata, movement_dir):
    records = []

    for row in metadata.itertuples(index=False):
        basename = Path(row.movement_filepath).name

        member = (
            "Questset/Incomplete data/"
            + row.participant_id
            + "/"
            + basename
        )

        if member not in z.namelist():
            raise FileNotFoundError(member)

        destination = movement_dir / basename

        with z.open(member) as source:
            with destination.open("wb") as target:
                copyfileobj(source, target)

        df = pd.read_csv(
            destination,
            usecols=["time"],
        )

        times = pd.to_numeric(
            df["time"], errors="coerce"
        ).to_numpy()

        finite = times[np.isfinite(times)]

        if len(finite) < 2:
            raise ValueError(
                f"Insufficient timestamps: {basename}"
            )

        if np.any(np.diff(finite) < 0):
            raise ValueError(
                f"Nonmonotonic timestamps: {basename}"
            )

        result = {
            "participant_id": row.participant_id,
            "session_number": row.session_number,
            "game_name": row.game_name,
            "movement_file": basename,
            "movement_rows": len(df),
            "first_timestamp": float(finite[0]),
            "last_timestamp": float(finite[-1]),
            "reported_movement_duration":
                row.movement_duration,
            "reported_traffic_duration":
                row.traffic_duration,
            "post_ssq_total": row.post_ssq_total,
            "high_risk": int(
                row.post_ssq_total > 30
            ),
        }

        for name, seconds in WINDOWS.items():
            eligible, coverage = check_window(
                finite, seconds
            )

            # Traffic coverage is checked here
            # using reported duration; raw packet
            # timestamp coverage still needs a
            # separate traffic-feature audit.
            traffic_ok = (
                row.traffic_duration >= seconds
            )

            result[f"movement_coverage_{name}"] = (
                coverage
            )

            result[f"eligible_{name}"] = bool(
                eligible and traffic_ok
            )

        records.append(result)

    return pd.DataFrame(records)


def run_original_extractor(
    metadata,
    movement_dir,
    temporary_dir,
    windows,
    tag,
):
    subset = metadata.copy()

    sessions_path = (
        temporary_dir / f"sessions_{tag}.csv"
    )

    output_path = (
        temporary_dir / f"features_{tag}.csv"
    )

    subset.to_csv(sessions_path, index=False)

    # Override module paths in memory only.
    # The original source code is unchanged.
    builder.RAW_MOVEMENT_DIR = movement_dir
    builder.SESSIONS_PATH = sessions_path
    builder.OUTPUT_PATH = output_path
    builder.WINDOWS = windows.copy()

    builder.main()

    if not output_path.exists():
        raise RuntimeError(
            f"Feature extractor did not save {tag}"
        )

    return pd.read_csv(output_path)


def main():
    original = pd.read_csv(ORIGINAL)

    if len(original) != 360:
        raise ValueError(
            "Original dataset is not 360 rows"
        )

    if original.duplicated(KEYS).any():
        raise ValueError(
            "Duplicate original session/window keys"
        )

    AUDIT_OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    with TemporaryDirectory() as temp:
        temp = Path(temp)

        movement_dir = temp / "movement"
        movement_dir.mkdir()

        with ZipFile(ARCHIVE) as z:
            metadata = load_incomplete_metadata(z)

            coverage = extract_and_audit(
                z, metadata, movement_dir
            )

        coverage.to_csv(
            AUDIT_OUTPUT, index=False
        )

        print("\n=== RAW WINDOW COVERAGE ===")

        for name in WINDOWS:
            print(
                name,
                int(coverage[
                    f"eligible_{name}"
                ].sum()),
                "eligible sessions"
            )

        eligible3 = coverage.loc[
            coverage.eligible_3min,
            ["participant_id", "session_number"]
        ]

        eligible5 = coverage.loc[
            coverage.eligible_5min,
            ["participant_id", "session_number"]
        ]

        meta3 = metadata.merge(
            eligible3,
            on=["participant_id", "session_number"],
            how="inner",
            validate="one_to_one",
        )

        meta5 = metadata.merge(
            eligible5,
            on=["participant_id", "session_number"],
            how="inner",
            validate="one_to_one",
        )

        print("\n=== FEATURE EXTRACTION ===")
        print("1/3-minute eligible sessions:", len(meta3))
        print("5-minute eligible sessions:", len(meta5))

        # First pass: only generate 1min and 3min
        # features for sessions covering 3 minutes.
        features3 = run_original_extractor(
            meta3,
            movement_dir,
            temp,
            {"1min": 60, "3min": 180},
            "short",
        )

        features3 = features3[
            features3.window.isin(
                ["1min", "3min"]
            )
        ].copy()

        # Second pass: full extractor only for
        # recordings covering the entire 5 minutes.
        features5 = run_original_extractor(
            meta5,
            movement_dir,
            temp,
            WINDOWS,
            "long",
        )

        features5 = features5[
            features5.window == "5min"
        ].copy()

        incomplete = pd.concat(
            [features3, features5],
            ignore_index=True,
        )

        if incomplete.duplicated(KEYS).any():
            raise ValueError(
                "Duplicate incomplete feature rows"
            )

        extra_columns = (
            set(incomplete.columns)
            - set(original.columns)
        )

        if extra_columns:
            raise ValueError(
                "Unexpected feature columns: "
                + str(extra_columns)
            )

        # Match the original schema and order.
        incomplete = incomplete.reindex(
            columns=original.columns
        )

        # Ensure features were generated only
        # for actual eligible observation windows.
        eligibility = coverage.melt(
            id_vars=[
                "participant_id", "session_number"
            ],
            value_vars=[
                "eligible_1min",
                "eligible_3min",
                "eligible_5min",
            ],
            var_name="window",
            value_name="eligible",
        )

        eligibility["window"] = (
            eligibility["window"]
            .str.replace("eligible_", "", regex=False)
        )

        checked = incomplete.merge(
            eligibility,
            on=KEYS,
            how="left",
            validate="one_to_one",
        )

        if not checked["eligible"].fillna(False).all():
            raise ValueError(
                "Feature row lacks sufficient coverage"
            )

        complete = original.copy()
        complete["cohort"] = "complete"

        incomplete["cohort"] = "incomplete"

        expanded = pd.concat(
            [complete, incomplete],
            ignore_index=True,
        )

        # Confirm original rows survived untouched.
        restored = expanded[
            expanded.cohort == "complete"
        ][original.columns].reset_index(drop=True)

        pd.testing.assert_frame_equal(
            original.reset_index(drop=True),
            restored,
            check_dtype=False,
            check_exact=True,
        )

        if expanded.duplicated(KEYS).any():
            raise ValueError(
                "Duplicate expanded session/window keys"
            )

        expected = (
            360 + 2 * len(meta3) + len(meta5)
        )

        if len(expanded) != expected:
            raise ValueError(
                "Unexpected expanded dataset size"
            )

        OUTPUT.parent.mkdir(
            parents=True, exist_ok=True
        )

        expanded.to_csv(
            OUTPUT, index=False
        )

    print("\n=== EXPANDED DATASET ===")
    print("Rows:", len(expanded))

    print("\nSessions by cohort and window:")
    print(
        expanded.groupby(
            ["cohort", "window"]
        ).size().to_string()
    )

    print("\nHigh-risk outcomes:")
    expanded["high_risk"] = (
        expanded.post_ssq_total > 30
    )

    print(
        expanded.groupby(
            ["cohort", "window"]
        )["high_risk"].agg(
            ["sum", "count", "mean"]
        ).round(4).to_string()
    )

    print("\nOriginal feature rows: unchanged")
    print("Saved:", OUTPUT)
    print("Saved:", AUDIT_OUTPUT)


if __name__ == "__main__":
    main()
