
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ARCHIVE = Path.home() / "Desktop/Grad/Questset.zip"
MASTER = Path("data/processed/questset_master_sessions.csv")
OUTPUT = Path("data/processed")

PREFIX = "Questset/Complete data/"
SECONDS = 180
CHANNELS = [
    "head_speed_mean",
    "head_speed_std",
    "head_speed_p95",
    "head_acceleration_mean",
    "angular_speed_mean",
    "valid_sample_fraction",
]

COLUMNS = [
    "time",
    "HeadPosX", "HeadPosY", "HeadPosZ",
    "HeadOrientationW", "HeadOrientationX",
    "HeadOrientationY", "HeadOrientationZ",
]


def extract_sequence(df):
    df = df[COLUMNS].copy()

    for column in COLUMNS:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=COLUMNS)
    df = df.sort_values("time")
    df = df.drop_duplicates("time")

    df = df[
        (df.time >= 0) & (df.time < SECONDS)
    ].copy()

    if len(df) < 4:
        raise ValueError("Insufficient movement samples")

    t = df.time.to_numpy(dtype=float)

    pos = df[
        ["HeadPosX", "HeadPosY", "HeadPosZ"]
    ].to_numpy(dtype=float)

    q = df[
        [
            "HeadOrientationW", "HeadOrientationX",
            "HeadOrientationY", "HeadOrientationZ"
        ]
    ].to_numpy(dtype=float)

    dt = np.diff(t)
    dp = np.diff(pos, axis=0)
    distance = np.linalg.norm(dp, axis=1)

    # Discard invalid timing and implausible tracking jumps.
    valid = (
        (dt >= 0.005)
        & (dt <= 0.10)
        & (distance <= 0.10)
    )

    speed = np.full(len(dt), np.nan)
    speed[valid] = distance[valid] / dt[valid]

    # Head angular speed from quaternion changes.
    qnorm = np.linalg.norm(q, axis=1)
    qvalid = np.isfinite(qnorm) & (qnorm > 1e-8)

    q_normalized = np.zeros_like(q)
    q_normalized[qvalid] = (
        q[qvalid] / qnorm[qvalid, None]
    )

    dots = np.sum(
        q_normalized[:-1] * q_normalized[1:],
        axis=1
    )
    dots = np.clip(np.abs(dots), 0, 1)

    angles = 2 * np.arccos(dots)

    angular_speed = np.full(len(dt), np.nan)
    valid_rotation = (
        (dt >= 0.005)
        & (dt <= 0.10)
        & qvalid[:-1]
        & qvalid[1:]
    )
    angular_speed[valid_rotation] = (
        angles[valid_rotation] / dt[valid_rotation]
    )

    # Acceleration magnitude from consecutive valid
    # velocity vectors, rather than speed differences.
    velocity = np.full((len(dt), 3), np.nan)
    velocity[valid] = (
        dp[valid] / dt[valid, None]
    )

    acceleration = np.full(len(dt), np.nan)

    if len(dt) >= 2:
        midtime = (t[:-1] + t[1:]) / 2
        acc_dt = np.diff(midtime)

        valid_acc = (
            np.all(np.isfinite(velocity[:-1]), axis=1)
            & np.all(np.isfinite(velocity[1:]), axis=1)
            & (acc_dt >= 0.005)
            & (acc_dt <= 0.10)
        )

        acceleration_values = np.full(
            len(acc_dt), np.nan
        )

        acceleration_values[valid_acc] = (
            np.linalg.norm(
                velocity[1:][valid_acc]
                - velocity[:-1][valid_acc],
                axis=1,
            )
            / acc_dt[valid_acc]
        )

        # Align acceleration with the later velocity step.
        acceleration[1:] = acceleration_values

    # Each row represents the interval ending at t[i+1].
    step_time = (t[:-1] + t[1:]) / 2
    bins = np.floor(step_time).astype(int)

    sequence = np.zeros(
        (SECONDS, len(CHANNELS)), dtype=np.float32
    )
    counts = np.zeros(SECONDS, dtype=int)

    def safe_stats(values):
        values = values[np.isfinite(values)]
        if len(values) == 0:
            return 0.0, 0.0, 0.0

        return (
            float(np.mean(values)),
            float(np.std(values)),
            float(np.percentile(values, 95)),
        )

    for second in range(SECONDS):
        mask = bins == second
        counts[second] = int(mask.sum())

        s = speed[mask]
        a = acceleration[mask]
        w = angular_speed[mask]

        s_mean, s_std, s_p95 = safe_stats(s)
        a_mean, _, _ = safe_stats(a)
        w_mean, _, _ = safe_stats(w)

        valid_fraction = (
            float(np.isfinite(s).mean())
            if len(s) else 0.0
        )

        sequence[second] = [
            s_mean,
            s_std,
            s_p95,
            a_mean,
            w_mean,
            valid_fraction,
        ]

    coverage = float(np.mean(counts > 0))
    valid_coverage = float(
        np.mean(sequence[:, -1] > 0)
    )

    if not np.isfinite(sequence).all():
        raise ValueError("Nonfinite temporal features")

    return sequence, coverage, valid_coverage


def main(limit):
    master = pd.read_csv(MASTER)

    master = master.sort_values([
        "participant_id", "session_number"
    ]).reset_index(drop=True)

    if master.duplicated([
        "participant_id", "session_number"
    ]).any():
        raise ValueError("Duplicate sessions in master")

    if limit:
        master = master.head(limit)

    sequences = []
    metadata = []

    with ZipFile(ARCHIVE) as archive:
        names = set(archive.namelist())

        for i, session in master.iterrows():
            member = (
                PREFIX + str(session["movement_filepath"])
            )

            if member not in names:
                raise FileNotFoundError(member)

            with archive.open(member) as handle:
                df = pd.read_csv(
                    handle, usecols=COLUMNS
                )

            sequence, coverage, valid_coverage = (
                extract_sequence(df)
            )

            sequences.append(sequence)

            metadata.append({
                "participant_id": session["participant_id"],
                "session_number": session["session_number"],
                "game_name": session["game_name"],
                "pre_ssq_total": session["pre_ssq_total"]
                    if "pre_ssq_total" in session
                    else np.nan,
                "post_ssq_total": session["post_ssq_total"]
                    if "post_ssq_total" in session
                    else np.nan,
                "coverage": coverage,
                "valid_coverage": valid_coverage,
            })

            print(
                f"[{i + 1}/{len(master)}] "
                f"{session['participant_id']} "
                f"session {session['session_number']} "
                f"coverage={coverage:.3f} "
                f"valid={valid_coverage:.3f}",
                flush=True
            )

    X = np.stack(sequences)
    info = pd.DataFrame(metadata)

    prefix = (
        "questset_temporal_test"
        if limit else "questset_temporal_3min"
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT / f"{prefix}.npz",
        X=X,
        channels=np.array(CHANNELS),
    )

    info.to_csv(
        OUTPUT / f"{prefix}_metadata.csv",
        index=False
    )

    print("\n=== TEMPORAL DATASET SUMMARY ===")
    print("Shape:", X.shape)
    print("Channels:", CHANNELS)
    print("Participants:", info.participant_id.nunique())
    print("Minimum coverage:", info.coverage.min())
    print("Mean coverage:", info.coverage.mean())
    print(
        "Minimum valid coverage:",
        info.valid_coverage.min()
    )
    print("NaN values:", int(np.isnan(X).sum()))
    print("Saved prefix:", prefix)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    main(args.limit)
