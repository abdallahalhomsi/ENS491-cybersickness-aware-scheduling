
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ARCHIVE = Path.home() / "Desktop/Grad/Questset.zip"
MASTER = Path("data/processed/questset_master_sessions.csv")
OUTPUT = Path("data/processed/questset_full_traffic_features.csv")

WINDOWS = {"1min": 60, "3min": 180, "5min": 300}
PREFIX = "Questset/Complete data/"
CHUNK_SIZE = 100_000


def summarize_traffic(df, seconds):
    w = df.loc[(df["time"] >= 0) & (df["time"] < seconds)]
    if w.empty:
        return None

    size = w["size"].to_numpy(dtype=float)
    times = np.sort(w["time"].to_numpy(dtype=float))
    dl = w["direction"].eq("DL").to_numpy()
    ul = w["direction"].eq("UL").to_numpy()

    count = len(w)
    dl_count = int(dl.sum())
    ul_count = int(ul.sum())
    dl_bytes = float(size[dl].sum())
    ul_bytes = float(size[ul].sum())

    # Observation-window-normalized rates.
    duration = float(seconds)

    # Interarrival statistics, including simultaneous timestamps.
    interarrival = np.diff(times)

    # One-second packet counts to measure traffic variability.
    bins = np.bincount(
        np.floor(times).astype(int),
        minlength=seconds
    )[:seconds]

    result = {
        "packet_count_total": count,
        "packet_count_dl": dl_count,
        "packet_count_ul": ul_count,
        "packet_rate_total": count / duration,
        "packet_rate_dl": dl_count / duration,
        "packet_rate_ul": ul_count / duration,
        "bytes_total": float(size.sum()),
        "bytes_dl": dl_bytes,
        "bytes_ul": ul_bytes,
        "bitrate_mbps_total": float(size.sum() * 8 / duration / 1e6),
        "bitrate_mbps_dl": dl_bytes * 8 / duration / 1e6,
        "bitrate_mbps_ul": ul_bytes * 8 / duration / 1e6,
        "dl_ul_packet_ratio": dl_count / max(ul_count, 1),
        "packet_size_mean": float(np.mean(size)),
        "packet_size_std": float(np.std(size)),
        "packet_size_p95": float(np.percentile(size, 95)),
        "packet_rate_1s_std": float(np.std(bins)),
        "packet_rate_1s_p95": float(np.percentile(bins, 95)),
        "packet_rate_1s_max": float(np.max(bins)),
    }

    if len(interarrival):
        result.update({
            "interarrival_mean": float(np.mean(interarrival)),
            "interarrival_std": float(np.std(interarrival)),
            "interarrival_p95": float(
                np.percentile(interarrival, 95)
            ),
        })
    else:
        result.update({
            "interarrival_mean": np.nan,
            "interarrival_std": np.nan,
            "interarrival_p95": np.nan,
        })

    return result


def read_first_five_minutes(archive, member):
    # Chunked reads avoid loading entire lengthy sessions.
    parts = []

    with archive.open(member) as handle:
        reader = pd.read_csv(
            handle,
            usecols=["time", "size", "direction"],
            chunksize=CHUNK_SIZE,
        )

        for chunk in reader:
            chunk["time"] = pd.to_numeric(
                chunk["time"], errors="coerce"
            )
            chunk["size"] = pd.to_numeric(
                chunk["size"], errors="coerce"
            )

            valid = chunk.loc[
                chunk["time"].notna()
                & chunk["size"].notna()
                & np.isfinite(chunk["time"])
                & np.isfinite(chunk["size"])
                & (chunk["time"] >= 0)
                & (chunk["time"] < 300)
                & (chunk["size"] >= 0),
                ["time", "size", "direction"]
            ]

            if not valid.empty:
                parts.append(valid)

    if not parts:
        return pd.DataFrame(
            columns=["time", "size", "direction"]
        )

    return pd.concat(parts, ignore_index=True)


def main(limit):
    master = pd.read_csv(MASTER)

    if master.duplicated(
        ["participant_id", "session_number"]
    ).any():
        raise ValueError("Duplicate master session identifiers")

    if limit:
        master = master.head(limit)

    rows = []
    missing = []

    with ZipFile(ARCHIVE) as archive:
        names = set(archive.namelist())

        for number, (_, session) in enumerate(
            master.iterrows(), 1
        ):
            member = PREFIX + str(session["traffic_filepath"])

            if member not in names:
                missing.append(member)
                continue

            print(
                f"[{number}/{len(master)}] "
                f"{session['participant_id']} "
                f"session {session['session_number']}",
                flush=True
            )

            traffic = read_first_five_minutes(archive, member)

            for window_name, seconds in WINDOWS.items():
                features = summarize_traffic(traffic, seconds)

                if features is None:
                    continue

                rows.append({
                    "participant_id": session["participant_id"],
                    "session_number": session["session_number"],
                    "window": window_name,
                    "window_seconds": seconds,
                    "game_name": session["game_name"],
                    **features,
                })

            del traffic

    output = pd.DataFrame(rows)

    print("\n=== EXTRACTION SUMMARY ===")
    print("Sessions requested:", len(master))
    print("Missing recordings:", len(missing))
    print("Rows generated:", len(output))

    if not output.empty:
        print("\nRows by window:")
        print(output["window"].value_counts().to_string())

        duplicates = output.duplicated([
            "participant_id", "session_number", "window"
        ]).sum()

        print("Duplicate session/window rows:", duplicates)

        if duplicates:
            raise ValueError("Duplicate output rows")

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)

        destination = (
            OUTPUT.with_name("questset_traffic_test.csv")
            if limit else OUTPUT
        )

        output.to_csv(destination, index=False)
        print("\nSaved:", destination)

    if missing:
        print("\nMissing archive members:")
        for name in missing[:10]:
            print(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Process only the first N master sessions"
    )
    args = parser.parse_args()

    main(args.limit)
