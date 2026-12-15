"""
ENS491: Estimate three-state discomfort transition frequencies from longitudinal FMS.

INPUT: ZIP archive of pvtryan1024/2025_Cybersickness_dataset CSV sessions.
Columns per dataset README: timestamp(s), FMS(0-20), acceleration, etc.
This estimates an *unconditioned observed baseline*, NOT network-dependent effects.
Run:
 python3 three_state_model/estimate_fms_transitions.py data/raw/2025_Cybersickness_dataset-main.zip
"""
import argparse
import csv
import io
import json
import math
import zipfile
from pathlib import Path

STATE_LABELS = ["Comfortable (FMS 0)", "Mild (FMS 1-6)", "High (FMS 7-20)"]
EPOCH_SECONDS = 60
LAST_EPOCH_SECONDS = 180
NEAREST_TOLERANCE_SECONDS = 2.0
SMOOTHING_ALPHA = 0.5  # Jeffreys pseudo-count per next-state column, provisional


def to_state(fms):
    if not math.isfinite(fms) or fms < 0 or fms > 20:
        return None
    return 0 if fms == 0 else (1 if fms <= 6 else 2)


def load_session(csv_bytes):
    measurements = []
    stream = io.TextIOWrapper(io.BytesIO(csv_bytes), encoding="utf-8-sig", errors="replace")
    for row in csv.reader(stream):
        if len(row) < 2:
            continue
        try:
            time = float(row[0])
            fms = float(row[1])
        except ValueError:
            continue
        label = to_state(fms)
        if math.isfinite(time) and time >= 0 and label is not None:
            measurements.append((time, label))
    measurements.sort()
    return measurements


def sampled_labels(measurements, interval_seconds):
    """Select nearest genuine recorded FMS reading to each clock epoch.

    No interpolation or carrying forward; missing epochs have label None.
    Pair only consecutive epochs of the SAME session.
    """
    labels = []
    for target in range(0, LAST_EPOCH_SECONDS + 1, interval_seconds):
        if not measurements:
            labels.append(None)
            continue
        time, label = min(measurements, key=lambda v: abs(v[0] - target))
        labels.append(label if abs(time - target) <= NEAREST_TOLERANCE_SECONDS else None)
    return labels


def estimate(zip_path, step_seconds=EPOCH_SECONDS, alpha=SMOOTHING_ALPHA):
    counts = [[0] * 3 for _ in range(3)]
    sessions_total = sessions_used = pairs = 0
    with zipfile.ZipFile(zip_path) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        for name in names:
            sessions_total += 1
            points = load_session(archive.read(name))
            labels = sampled_labels(points, step_seconds)
            session_pairs = 0
            for current, following in zip(labels, labels[1:]):
                if current is None or following is None:
                    continue
                counts[current][following] += 1
                session_pairs += 1
                pairs += 1
            if session_pairs:
                sessions_used += 1
    if not pairs:
        raise RuntimeError("No valid observed FMS transitions. Check file and sampling interval.")
    matrices = [
        [(value + alpha) / (sum(row) + 3 * alpha) for value in row]
        for row in counts
    ]
    assert all(abs(sum(row) - 1.0) < 1e-12 for row in matrices)
    return {
        "source": "2025_Cybersickness_dataset (longitudinal FMS)",
        "network_effects_identified": False,
        "states": STATE_LABELS,
        "sample_interval_seconds": step_seconds,
        "epochs_seconds": list(range(0, LAST_EPOCH_SECONDS + 1, step_seconds)),
        "nearest_sample_tolerance_seconds": NEAREST_TOLERANCE_SECONDS,
        "smoothing_alpha_per_cell": alpha,
        "total_session_files": sessions_total,
        "sessions_with_one_or_more_valid_pairs": sessions_used,
        "valid_transition_pairs": pairs,
        "counts_rows_current_cols_next": counts,
        "matrix_rows_current_cols_next": matrices,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_zip", type=Path)
    parser.add_argument("--interval", type=int, choices=(30, 60, 90), default=60)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "fms_baseline_transitions.json")
    args = parser.parse_args()
    result = estimate(args.dataset_zip, step_seconds=args.interval)
    print("DATASET:", args.dataset_zip)
    print("SESSIONS:", result["sessions_with_one_or_more_valid_pairs"],
          "used /", result["total_session_files"], "CSV files")
    print("OBSERVED PAIRS:", result["valid_transition_pairs"])
    print("STATES:", " | ".join(result["states"]))
    print("\nOBSERVED TRANSITION COUNTS (rows=current, columns=next):")
    for row in result["counts_rows_current_cols_next"]:
        print("  ", row)
    print("\nSMOOTHED SEVERITY-ONLY BASELINE P (rows=current, cols=next):")
    for row in result["matrix_rows_current_cols_next"]:
        print("  ", "[" + ", ".join("{:.4f}".format(v) for v in row) + "]")
    print("\nWARNING: This dataset does not contain measured network delay/expiry.")
    print("The matrix is a motion/task-conditioned observational baseline,")
    print("not P_good, P_moderate, or P_poor. Do NOT claim network effects from it.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("SAVED:", args.output)


if __name__ == "__main__":
    main()
