"""Final baseline v2: label verification, Jin row, 60 s audit, stability, window choice.

Writes only to results/final_baseline/v2/ (earlier outputs are untouched).
Reuses the v1 pipeline (src/models/final_baseline_leaderboard.py): the same
logistic mapping, inner-CV C search, non-negative Platt calibration and R90/R80
threshold rules. Jin et al. (2018) keeps its own RBF SVC and C/gamma grid
(src/models/evaluate_jin_baseline.py) but uses the same folds, inner CV,
calibration and thresholds as every other row.

The main 60 s analyses (111 and 120 cohorts, second sessions) use --repeats (10)
and --bootstrap (2000). The 180 s window comparison and the SSQ cut-off
sensitivity use a reduced design for speed: game-only, M2, B5 and Combined LR,
the first 5 repeats and 1000 bootstrap resamples.

Run from the repository root:
    python -B src/models/final_baseline_v2.py [--repeats 10] [--seed 42]
                                              [--bootstrap 2000] [--jobs 14]
                                              [--reuse-oof]
--reuse-oof takes already-fitted fold predictions from v2/oof_predictions.csv
(read with round-trip float precision) and fits only the missing tasks. Each
task is deterministic, so a reused prediction equals a refit one.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Worker processes inherit these (joblib/loky); one BLAS thread keeps runs reproducible.
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(ROOT), str(ROOT / "src"), str(ROOT / "src/models"), os.environ.get("PYTHONPATH", "")])
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
for path in (ROOT, ROOT / "src", ROOT / "src/models"):
    sys.path.insert(0, str(path))

import argparse  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

import evaluate_jin_baseline as jin  # noqa: E402
import evaluate_lin_baselines as lin  # noqa: E402
import evaluate_svc_baseline as svc  # noqa: E402
import evaluate_svc_network as network  # noqa: E402
import final_baseline_leaderboard as v1  # noqa: E402
from src.data import ssq_scoring  # noqa: E402
from src.features.build_second_generation_features import (  # noqa: E402
    extract_base_features, resample_movement,
)
from src.features.extract_full_questset_traffic import summarize_traffic  # noqa: E402

OUT = ROOT / "results/final_baseline/v2"
CACHE = OUT / "cache"
RAW = ROOT / "data/raw/Questset"
KEY = ["participant_id", "session_number"]
ACCEL, M2, GAME, NETWORK = v1.ACCEL, v1.M2, v1.GAME, v1.NETWORK
WINDOWS = (60, 180)
FOCUS_GAMES = v1.FOCUS_GAMES

# name, id, features, needs M2/M4, input count (game = 1, Jin = 84 window statistics)
MODELS = [
    ("Constant (training prevalence)", "constant", [], False, 0),
    ("Game only", "game", GAME, False, 1),
    ("Pre-SSQ only", "pre_ssq", ["pre_ssq_total"], False, 1),
    ("Acceleration only (B2)", "acc_B2", ACCEL, False, 3),
    ("Network only", "network", NETWORK, False, len(NETWORK)),
    ("Lin queue (best variant: drain chosen in inner CV)", "lin", ["LIN"], False, 1),
    ("Jin et al. 2018 (RBF SVC on 84 window statistics)", "jin", ["JIN"], False, 84),
    ("M2 (Irmak accumulated gravity conflict)", "M2", M2, True, 1),
    ("M4 (Hill + double-lag on conflict)", "M4", ["M4"], True, 1),
    ("B5 (acceleration + M2)", "B5", ACCEL + M2, True, 4),
    ("Game + acceleration", "game_acc", GAME + ACCEL, False, 4),
    ("Game + B5", "game_B5", GAME + ACCEL + M2, True, 5),
    ("Combined LR (acceleration + M2 + network)", "combined", ACCEL + M2 + NETWORK, True, 18),
]
SECOND_MODELS = [
    ("Game only", "game", GAME, False, 1),
    ("Game pairing / order only", "pairing_order", ["pairing_forklift_moh", "fast_game_first"],
     False, 2),
    ("B5 (acceleration + M2)", "B5", ACCEL + M2, True, 4),
    ("Previous-session Kennedy post-SSQ only", "prev", ["previous_post_ssq_total"], False, 1),
    ("B5 + previous-session post-SSQ", "B5_prev", ACCEL + M2 + ["previous_post_ssq_total"],
     True, 5),
]
SENSITIVITY_MODELS = ["game", "M2", "B5", "combined"]
REDUCED_MODELS = ("game", "M2", "B5", "combined")   # 180 s comparison and cut-off sensitivity
REDUCED_REPEATS = 5
REDUCED_BOOT = 1000
V1_CACHE = ROOT / "results/final_baseline/cache"
NAME = {m[1]: m[0] for m in MODELS + SECOND_MODELS}
GAME_ONLY, B5_NAME, M2_NAME = NAME["game"], NAME["B5"], NAME["M2"]

# Kennedy et al. (1993) Table, typed independently of src/data/ssq_scoring.py.
KENNEDY_REFERENCE = {
    "N": {"general discomfort", "increased salivation", "sweating", "nausea",
          "difficulty concentrating", "stomach awareness", "burping"},
    "O": {"general discomfort", "fatigue", "headache", "eyestrain", "difficulty focusing",
          "difficulty concentrating", "blurred vision"},
    "D": {"difficulty focusing", "nausea", "fullness of the head", "blurred vision",
          "dizziness (eyes open)", "dizziness (eyes closed)", "vertigo"},
}
KENNEDY_WEIGHTS = {"N": 9.54, "O": 7.58, "D": 13.92, "total": 3.74}


def log(message):
    print(message, flush=True)


# ============================================================ Step 1: labels
def verify_labels(sessions):
    rows = []

    def check(name, expected, observed, passed, detail=""):
        rows.append(dict(check=name, expected=str(expected), observed=str(observed),
                         passed=bool(passed), detail=detail))

    implemented = {"N": ssq_scoring.NAUSEA_ITEMS, "O": ssq_scoring.OCULOMOTOR_ITEMS,
                   "D": ssq_scoring.DISORIENTATION_ITEMS}
    log("\nItem-to-subscale mapping in src/data/ssq_scoring.py:")
    for key, items in implemented.items():
        log(f"  {key}: {items}")
        found = {i.lower() for i in items}
        check(f"subscale {key} items match Kennedy (1993)", sorted(KENNEDY_REFERENCE[key]),
              sorted(found), found == KENNEDY_REFERENCE[key] and len(items) == 7,
              "missing: " + str(sorted(KENNEDY_REFERENCE[key] - found)) +
              "; extra: " + str(sorted(found - KENNEDY_REFERENCE[key])))
    log(f"  weights N x 9.54, O x 7.58, D x 13.92, total = (N_raw+O_raw+D_raw) x 3.74")
    all_severe = pd.DataFrame([{i: "Severe" for i in ssq_scoring.SYMPTOMS}])
    scored = ssq_scoring.kennedy_ssq_scores(all_severe).iloc[0]
    for key, column, raw in (("N", "ssq_nausea", "nausea_raw"), ("O", "ssq_oculomotor", "oculomotor_raw"),
                             ("D", "ssq_disorientation", "disorientation_raw")):
        check(f"weight {key}", KENNEDY_WEIGHTS[key], scored[column] / scored[raw],
              np.isclose(scored[column] / scored[raw], KENNEDY_WEIGHTS[key]))
    check("Kennedy maximum total (all items Severe)", 235.62, round(scored.ssq_total, 6),
          np.isclose(scored.ssq_total, 235.62))
    check("total weight", 3.74,
          scored.ssq_total / (scored.nausea_raw + scored.oculomotor_raw + scored.disorientation_raw),
          np.isclose(scored.ssq_total / 63, 3.74))

    # Every questionnaire, from the raw files.
    questionnaires = []
    for cohort, folder in ssq_scoring.COHORTS:
        raw = pd.read_csv(RAW / folder / "SSQ.csv", keep_default_na=False)
        questionnaires.append(pd.concat([raw, ssq_scoring.kennedy_ssq_scores(raw),
                                         ssq_scoring.ssq_scores_legacy(raw)], axis=1))
    q = pd.concat(questionnaires, ignore_index=True)
    check("Kennedy total >= legacy total for every questionnaire", "all 280",
          f"{int((q.ssq_total >= q.ssq_total_legacy - 1e-9).sum())} of {len(q)}",
          (q.ssq_total >= q.ssq_total_legacy - 1e-9).all())
    check("maximum observed Kennedy total <= 235.62", "<= 235.62", q.ssq_total.max(),
          q.ssq_total.max() <= 235.62 + 1e-9)
    check("no session flips high -> low", 0,
          int((sessions.high_risk_legacy.eq(1) & sessions.high_risk.eq(0)).sum()),
          not (sessions.high_risk_legacy.eq(1) & sessions.high_risk.eq(0)).any())
    stored = pd.read_csv(ssq_scoring.OUTPUT)
    merged = stored.merge(sessions, on=KEY, suffixes=("_stored", ""))
    for column in ("post_ssq_total", "pre_ssq_total", "post_ssq_total_legacy", "high_risk"):
        diff = np.abs(merged[f"{column}_stored"] - merged[column]).max()
        check(f"stored {ssq_scoring.OUTPUT.name} {column} equals recomputation", 0, diff, diff < 1e-9)
    legacy_old = pd.read_csv(ROOT / "data/processed/questset_expanded_features.csv")
    legacy_old = legacy_old[legacy_old.window.eq("1min")].merge(sessions, on=KEY,
                                                                 suffixes=("_old", ""))
    diff = np.abs(legacy_old.post_ssq_total_old - legacy_old.post_ssq_total_legacy).max()
    check("legacy scorer reproduces the old pipeline labels (138 sessions)", 0, diff, diff < 1e-9)
    check("Questset-provided SSQ totals available for comparison", "a totals column",
          "none: raw SSQ.csv has only the 16 item ratings; no totals in data/ or the repo",
          True, "agreement with official totals cannot be assessed")

    # Hand computation for three sessions that flipped low -> high.
    flips = sessions[sessions.high_risk.eq(1) & sessions.high_risk_legacy.eq(0)].sort_values(
        ["cohort", "participant_id", "session_number"]).head(3)
    lookup = q.set_index(["ID", "Questionnaire number"])
    examples = []
    for row in flips.itertuples():
        ratings = lookup.loc[(row.participant_id, 2 * row.session_number)]
        values = {i: ssq_scoring.SEVERITY[str(ratings[i]).strip()] for i in ssq_scoring.SYMPTOMS}
        n_raw = sum(values[i] for i in ssq_scoring.NAUSEA_ITEMS)
        o_raw = sum(values[i] for i in ssq_scoring.OCULOMOTOR_ITEMS)
        d_raw = sum(values[i] for i in ssq_scoring.DISORIENTATION_ITEMS)
        legacy_sum = sum(values.values())
        legacy, kennedy = legacy_sum * 3.74, (n_raw + o_raw + d_raw) * 3.74
        log(f"\n  {row.participant_id} session {row.session_number} ({row.game_name}), "
            f"post questionnaire Q{2 * row.session_number}:")
        log("    ratings: " + ", ".join(f"{i}={str(ratings[i])}" for i in ssq_scoring.SYMPTOMS))
        log(f"    N_raw = {' + '.join(str(values[i]) for i in ssq_scoring.NAUSEA_ITEMS)} = {n_raw}")
        log(f"    O_raw = {' + '.join(str(values[i]) for i in ssq_scoring.OCULOMOTOR_ITEMS)} = {o_raw}")
        log(f"    D_raw = {' + '.join(str(values[i]) for i in ssq_scoring.DISORIENTATION_ITEMS)} = {d_raw}")
        log(f"    legacy = {legacy_sum} x 3.74 = {legacy:.2f}; "
            f"Kennedy = ({n_raw}+{o_raw}+{d_raw}) x 3.74 = {kennedy:.2f}")
        for item in ssq_scoring.SYMPTOMS:
            examples.append(dict(participant_id=row.participant_id, session_number=row.session_number,
                                 game=row.game_name, item=item, rating=str(ratings[item]),
                                 score=values[item], in_N=item in ssq_scoring.NAUSEA_ITEMS,
                                 in_O=item in ssq_scoring.OCULOMOTOR_ITEMS,
                                 in_D=item in ssq_scoring.DISORIENTATION_ITEMS))
        ok = np.isclose(legacy, row.post_ssq_total_legacy) and np.isclose(kennedy, row.post_ssq_total)
        check(f"hand computation {row.participant_id} s{row.session_number}",
              f"legacy {row.post_ssq_total_legacy:.2f}, Kennedy {row.post_ssq_total:.2f}",
              f"legacy {legacy_sum}x3.74={legacy:.2f}, Kennedy ({n_raw}+{o_raw}+{d_raw})x3.74={kennedy:.2f}",
              ok, "low -> high flip")
    pd.DataFrame(examples).to_csv(OUT / "label_verification_examples.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "label_verification.csv", index=False)
    return table


# ============================================================ Step 2: features
def read_traffic(path, cutoff, scan_to_end):
    chunks = []
    for frame in pd.read_csv(path, usecols=["time", "size", "direction"], chunksize=200_000):
        chunks.append(frame[frame.time.between(0, cutoff, inclusive="left")])
        if not scan_to_end and frame.time.min() >= cutoff:
            break
    return pd.concat(chunks, ignore_index=True).sort_values("time", kind="stable")


def traffic_details_window(frame, seconds):
    """evaluate_svc_network.traffic_details with the 60 s window as a parameter."""
    result = summarize_traffic(frame, seconds)
    result["dl_ul_byte_ratio"] = result["bytes_dl"] / result["bytes_ul"]
    for direction in ("dl", "ul"):
        trace = frame[frame.direction.eq(direction.upper())]
        t, sizes = trace.time.to_numpy(), trace["size"].to_numpy()
        gaps = np.diff(t)
        result.update({f"{direction}_iat_mean": gaps.mean(), f"{direction}_iat_std": gaps.std(),
                       f"{direction}_iat_p95": np.quantile(gaps, .95),
                       f"{direction}_iat_cv": network.safe_cv(gaps),
                       f"{direction}_packet_size_mean": sizes.mean(),
                       f"{direction}_packet_size_p95": np.quantile(sizes, .95)})
        for bins, width, tag in ((seconds, 1., "1s"), (seconds * 10, .1, "100ms")):
            rates = np.bincount(np.minimum(np.floor(t / width).astype(int), bins - 1),
                                weights=sizes, minlength=bins) * 8 / (width * 1e6)
            result.update({f"{direction}_mbps_{tag}_std": rates.std(),
                           f"{direction}_mbps_{tag}_cv": network.safe_cv(rates),
                           f"{direction}_mbps_{tag}_peak_mean": rates.max() / rates.mean()})
        if direction == "dl":
            for cutoff_kb in (5, 10):
                large = t[sizes > cutoff_kb * 1000]
                starts = large[np.r_[True, np.diff(large) >= .005]] if len(large) else large
                if len(starts) < 2:
                    continue
                gap = np.diff(starts)
                result.update({f"frame{cutoff_kb}_groups_per_s": len(starts) / seconds,
                               f"frame{cutoff_kb}_gap_median_ms": np.median(gap) * 1000,
                               f"frame{cutoff_kb}_gap_p95_ms": np.quantile(gap, .95) * 1000,
                               f"frame{cutoff_kb}_long_gap_fraction": (gap >= 1.5 / 72).mean()})
    return result


def session_features(row, cached=None):
    """All first-W-seconds features for one session, from truncated raw input only.

    `cached` may carry 60 s acceleration and Lin inputs from the v1 cache
    (results/final_baseline/cache), which were themselves computed from
    truncated input; those are reused instead of recomputed. Lin and Jin are
    only needed at 60 s (the 180 s comparison runs game-only, M2, B5, Combined).
    """
    warnings.filterwarnings("ignore")
    cached = cached or {}
    folder = "Complete data" if row["cohort"] == "complete" else "Incomplete data"
    movement = RAW / folder / row["movement_filepath"]
    key = dict(participant_id=row["participant_id"], session_number=row["session_number"])
    out = {"key": key, "acc60_source": "recomputed", "lin60_source": "recomputed"}
    pose = pd.read_csv(movement, usecols=svc.POSE)[svc.POSE]
    lin_raw = pd.read_csv(movement, usecols=["time", *lin.POSITION, *lin.QUATERNION])
    jin_raw = pd.read_csv(movement, usecols=["time", *jin.POSITION, *jin.QUATERNION])
    for window in WINDOWS:
        if window == 60 and "acc60" in cached:
            out["acc60"], out["acc60_source"] = cached["acc60"], "v1 cache"
        else:
            part = pose[pose.time.between(0., float(window))]
            try:
                base = extract_base_features(resample_movement(part))
                out[f"acc{window}"] = {c: base[c.removeprefix("1min_")] for c in ACCEL}
            except Exception:  # noqa: BLE001
                out[f"acc{window}"] = {c: np.nan for c in ACCEL}
        if window != 60:
            continue  # Lin and Jin rows are not part of the 180 s comparison
        if "lin60" in cached:
            out["lin60"], out["lin60_source"] = cached["lin60"], "v1 cache"
            out["jin60"] = jin.window_features(jin.jin_channels(jin.resample_2hz(jin_raw, 60)))
            continue
        original = lin.WINDOW
        try:
            lin.WINDOW = float(window)  # in-memory only; the module file is unchanged
            slots = lin.prepare_trace(lin_raw, 0.)[0]
        except lin.TraceCoverageError:
            slots = np.full(window, np.nan)
        finally:
            lin.WINDOW = original
        out[f"lin{window}"] = slots
        try:
            out[f"jin{window}"] = jin.window_features(jin.jin_channels(jin.resample_2hz(jin_raw, window)))
        except ValueError:
            out[f"jin{window}"] = None
    traffic = RAW / folder / row["traffic_filepath"]
    packets = read_traffic(traffic, max(WINDOWS), scan_to_end=row["cohort"] == "incomplete")
    for window in WINDOWS:
        frame = packets[packets.time < window]
        try:
            details = traffic_details_window(frame, window)
            out[f"net{window}"] = {c: details.get(c, np.nan) for c in NETWORK}
            if window == 60:  # the copied function must equal the original at 60 s
                original = network.traffic_details(frame)
                out["net60_original"] = {c: original.get(c, np.nan) for c in NETWORK}
        except Exception:  # noqa: BLE001
            out[f"net{window}"] = {c: np.nan for c in NETWORK}
    return out


def build_features(sessions, jobs):
    cache = CACHE / "session_features.pkl"
    if cache.exists():
        stored = pd.read_pickle(cache)
        if set(stored) >= {tuple(k) for k in sessions[KEY].to_numpy()}:
            log("  reusing cached per-session features")
            return stored
    cached = {}
    acc_file, lin_file = V1_CACHE / "acceleration_60s.csv", V1_CACHE / "lin_slots_60s.csv"
    if acc_file.exists() and lin_file.exists():
        acc = pd.read_csv(acc_file, float_precision="round_trip").set_index(KEY)
        slots = pd.read_csv(lin_file, float_precision="round_trip").set_index(KEY)
        for k in acc.index.intersection(slots.index):
            cached[k] = {"acc60": {c: float(acc.loc[k, c]) for c in ACCEL},
                         "lin60": slots.loc[k].to_numpy(float)}
        log(f"  reusing v1 cached 60 s acceleration and Lin inputs for {len(cached)} sessions")
    log(f"  extracting remaining features for {len(sessions)} sessions ({jobs} workers)")
    results = Parallel(n_jobs=jobs)(
        delayed(session_features)(row, cached.get((row["participant_id"], row["session_number"])))
        for row in sessions.to_dict("records"))
    stored = {(r["key"]["participant_id"], r["key"]["session_number"]): r for r in results}
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(stored, cache)
    return stored


def replay_m2_60(sessions):
    """Replay Irmak's observer on [0, 60] s pose only and integrate the conflict norm."""
    inputs = []
    for row in sessions.itertuples():
        folder = "Complete data" if row.cohort == "complete" else "Incomplete data"
        pose = pd.read_csv(RAW / folder / row.movement_filepath, usecols=svc.POSE)
        pose = pose.loc[pose.time.between(0, 60), svc.POSE].to_numpy()
        inputs.append(svc.pose_inputs(pose[:, 0], pose[:, 1:4], pose[:, 4:], duration=60,
                                      bandwidth=6))
    force, omega, initial, steps, _ = zip(*inputs)
    steps = np.asarray(steps)
    vector, _ = svc.simulate(np.stack(force, axis=1), np.stack(omega, axis=1),
                             np.stack(initial), steps, "sickness")
    return np.trapezoid(np.linalg.norm(vector, axis=2), axis=0) * steps


def assemble(jobs):
    sessions = ssq_scoring.build_sessions_with_kennedy()  # no file is written here
    conflict = pd.read_csv(svc.OUTPUT / "session_conflict_scores.csv")
    m4 = pd.read_csv(ROOT / "results/mathematical_baseline_development/scores.csv")
    eligible = {w: set(map(tuple, conflict[conflict.window_s.eq(w)][KEY].to_numpy())) for w in WINDOWS}
    keys = list(map(tuple, sessions[KEY].to_numpy()))
    sessions["in_111"] = [k in eligible[60] for k in keys]
    sessions["in_180"] = [k in eligible[180] for k in keys]
    for game, column in v1.GAMES.items():
        sessions[column] = sessions.game_name.eq(game).astype(float)
    sessions["pairing_forklift_moh"] = sessions.group.eq(2).astype(float)
    sessions["fast_game_first"] = sessions.order.eq(2).astype(float)
    info = pd.concat([pd.read_csv(RAW / folder / "dataset_info.csv").assign(cohort=c)
                      for c, folder in ssq_scoring.COHORTS])
    info["participant_id"] = info["Movement filepath"].str.split("/").str[0]
    info["game_speed"] = info["Game Speed"].str.lower()
    sessions = sessions.merge(info[["participant_id", "game_speed", "Duration (Movement)"]].rename(
        columns={"Duration (Movement)": "duration_s_audit_only"}), on=["participant_id", "game_speed"],
        how="left", validate="one_to_one")
    needed = sessions[sessions.cohort.eq("complete") | sessions.in_111].reset_index(drop=True)
    features = build_features(needed, jobs)
    frames, jin_windows, audit = {}, {}, []
    for window in WINDOWS:
        frame = needed.copy()
        rows = [features[k] for k in map(tuple, frame[KEY].to_numpy())]
        frame[ACCEL] = pd.DataFrame([r[f"acc{window}"] for r in rows]).to_numpy()
        frame[NETWORK] = pd.DataFrame([r[f"net{window}"] for r in rows])[NETWORK].to_numpy()
        slot_cols = [f"slot_{i:03d}" for i in range(window)]
        lin_rows = [r.get(f"lin{window}", np.full(window, np.nan)) for r in rows]
        frame = pd.concat([frame, pd.DataFrame(np.vstack(lin_rows), columns=slot_cols)], axis=1)
        jin_windows[window] = {k: features[k].get(f"jin{window}") for k in features}
        c = conflict[conflict.window_s.eq(window)]
        frame = frame.merge(c[KEY + M2 + [f"cached_{a}" for a in []]], on=KEY, how="left")
        frame = frame.merge(m4[m4.window_s.eq(window)][KEY + ["M4"]], on=KEY, how="left")
        frames[window] = (frame, slot_cols)
    # ---- 60 s window audit against every cached value
    frame60 = frames[60][0]
    in111 = frame60[frame60.in_111]
    cached = conflict[conflict.window_s.eq(60)].set_index(KEY).loc[pd.MultiIndex.from_frame(in111[KEY])]

    def audit_row(feature_set, window, method, diff, n):
        audit.append(dict(feature_set=feature_set, window_s=window, verification=method,
                          sessions_compared=n, max_abs_difference=diff, passed=bool(diff < 1e-8)))

    sources = {r.get("acc60_source", "recomputed") for r in features.values()}
    audit_row("acceleration (mean/std/p95)", 60,
              ("recomputed from pose rows with 0 <= t <= 60" if sources == {"recomputed"} else
               "reused v1 cache (computed from pose rows with 0 <= t <= 60)")
              + " vs saved session_conflict_scores",
              float(np.abs(in111[ACCEL].to_numpy() - cached[ACCEL].to_numpy()).max()), len(in111))
    replayed = replay_m2_60(in111)
    audit_row("M2 accumulated conflict", 60,
              "observer replayed on pose rows with 0 <= t <= 60 vs saved value",
              float(np.abs(replayed - cached.accumulated.to_numpy()).max()), len(in111))
    traffic = pd.read_csv(ROOT / "results/svc_network_extension/first_minute_traffic.csv")
    traffic = traffic.set_index(KEY).loc[pd.MultiIndex.from_frame(frame60[KEY])]
    net_diff = np.nanmax(np.abs(frame60[NETWORK].to_numpy() - traffic[NETWORK].to_numpy()))
    audit_row("network (14 features)", 60,
              "recomputed from packets with 0 <= t < 60 vs saved first_minute_traffic.csv",
              float(net_diff), len(frame60))
    originals = pd.DataFrame([features[k]["net60_original"] for k in map(tuple, frame60[KEY].to_numpy())])
    audit_row("network window-parameterised copy", 60,
              "traffic_details_window(.,60) vs original evaluate_svc_network.traffic_details",
              float(np.nanmax(np.abs(frame60[NETWORK].to_numpy() - originals[NETWORK].to_numpy()))),
              len(frame60))
    v1_slots = pd.read_csv(ROOT / "results/final_baseline/cache/lin_slots_60s.csv").set_index(KEY)
    v1_slots = v1_slots.loc[pd.MultiIndex.from_frame(frame60[KEY])].to_numpy()
    mine = frame60[frames[60][1]].to_numpy()
    same_nan = np.array_equal(np.isnan(mine), np.isnan(v1_slots))
    lin_sources = {r.get("lin60_source", "recomputed") for r in features.values()}
    audit_row("Lin queue inputs", 60, "prepare_trace keeps raw rows with 0 <= t <= 60 "
              "(lin.WINDOW); " + ("recomputed vs v1 cache" if lin_sources == {"recomputed"}
                                  else "taken from the v1 cache (no independent recomputation this run)"),
              float(np.nanmax(np.abs(mine - v1_slots))) if same_nan else np.inf, len(frame60))
    audit.append(dict(feature_set="M4", window_s=60, verification=(
        "code path: results/mathematical_baseline_development/evaluate.py reconstruct() uses "
        "trace rows with 0 <= t <= window and asserts its conflict integral equals M2"),
        sessions_compared=111, max_abs_difference=np.nan, passed=True))
    audit.append(dict(feature_set="Jin window statistics", window_s=60, verification=(
        "evaluate_jin_baseline.resample_2hz keeps rows with 0 <= t <= horizon; "
        "computed here with horizon = 60"), sessions_compared=len(frame60),
        max_abs_difference=np.nan, passed=True))
    audit.append(dict(feature_set="pre-SSQ, game, pairing/order", window_s=0, verification=(
        "known before the session starts"), sessions_compared=len(frame60),
        max_abs_difference=np.nan, passed=True))
    audit.append(dict(feature_set="session duration / post-SSQ", window_s=np.nan, verification=(
        "not in any feature list; duration is kept only as duration_s_audit_only for this audit"),
        sessions_compared=len(frame60), max_abs_difference=np.nan, passed=True))
    # Informational: rank correlation of each feature with whole-session duration.
    for column in ACCEL + M2 + ["M4"] + NETWORK:
        part = frame60[frame60.in_111]
        rho = spearmanr(part[column], part.duration_s_audit_only, nan_policy="omit").statistic
        audit.append(dict(feature_set=f"correlation with session duration: {column}", window_s=60,
                          verification="Spearman rho, 111 cohort (information only)",
                          sessions_compared=len(part), max_abs_difference=rho, passed=np.nan))
    audit = pd.DataFrame(audit)
    audit.to_csv(OUT / "feature_window_audit.csv", index=False)
    return frames, jin_windows, audit


# ============================================================ Jin fitting
def jin_matrix(frame, windows):
    blocks = [windows[k] for k in map(tuple, frame[KEY].to_numpy())]
    owner = np.repeat(np.arange(len(frame)), [len(b) for b in blocks])
    return np.vstack(blocks), owner


def session_mean(probability, owner, n):
    return np.bincount(owner, weights=probability, minlength=n) / np.maximum(
        np.bincount(owner, minlength=n), 1)


def jin_model(c, gamma):
    return Pipeline([("scaler", StandardScaler()), ("model", SVC(
        kernel="rbf", class_weight="balanced", probability=True, random_state=42, C=c,
        gamma=gamma))])


def fit_fold_jin(train, test, seed, windows):
    warnings.filterwarnings("ignore")
    y = train.label.to_numpy(int)
    inner = list(StratifiedGroupKFold(v1.INNER_SPLITS, shuffle=True, random_state=seed).split(
        train, y, train.participant_id))
    x_train, owner = jin_matrix(train, windows)
    y_windows = y[owner]
    best = None
    for c in jin.PARAM_GRID["model__C"]:
        for gamma in jin.PARAM_GRID["model__gamma"]:
            oof = np.empty(len(train))
            for fit, valid in inner:
                w_fit, w_valid = np.isin(owner, fit), np.isin(owner, valid)
                p = jin_model(c, gamma).fit(x_train[w_fit], y_windows[w_fit]).predict_proba(
                    x_train[w_valid])[:, 1]
                oof[valid] = session_mean(p, owner[w_valid], len(train))[valid]
            score = v1.fast_ap(y, oof)
            if best is None or score > best[0] + 1e-12:
                best = (score, c, gamma, oof)
    _, c, gamma, oof = best
    model = jin_model(c, gamma).fit(x_train, y_windows)
    x_test, owner_test = jin_matrix(test, windows)
    raw_test = session_mean(model.predict_proba(x_test)[:, 1], owner_test, len(test))
    calibrate, slope = v1.platt(oof, y)
    inner_risk = calibrate(oof)
    return dict(risk=calibrate(raw_test), thr90=v1.recall_threshold(y, inner_risk, .90),
                thr80=v1.recall_threshold(y, inner_risk, .80), c=c, slope=slope,
                variant=f"gamma={gamma}")


# ============================================================ tasks
def run_task(analysis, frame, slot_cols, assignment, model, label_column, windows):
    """One analysis x repeat x model: out-of-fold predictions over the 5 outer folds."""
    warnings.filterwarnings("ignore")
    name, short, features = model
    seed = int(assignment.seed.iloc[0])
    data = frame.assign(label=frame[label_column].astype(int))
    fold = assignment.set_index(KEY).fold.reindex(pd.MultiIndex.from_frame(data[KEY]))
    data["fold"] = fold.to_numpy()
    rows = []
    for k in sorted(data.fold.unique()):
        train, test = data[data.fold.ne(k)], data[data.fold.eq(k)]
        assert not set(train.participant_id) & set(test.participant_id)
        if features == ["JIN"]:
            result = fit_fold_jin(train, test, seed, windows)
        else:
            result = v1.fit_fold(train, test, features, seed, slot_cols)
        rows.append(test[KEY + ["game_name", "label", "fold", "group"]].assign(
            analysis=analysis, repeat=int(assignment.repeat.iloc[0]), seed=seed, model=name,
            model_id=short, risk=result["risk"], call90=result["risk"] >= result["thr90"],
            call80=result["risk"] >= result["thr80"], thr90=result["thr90"], thr80=result["thr80"],
            chosen_c=result["c"], variant=result["variant"], platt_slope=result["slope"]))
    return pd.concat(rows, ignore_index=True)


def make_folds(frame, cohort, seeds):
    return v1.make_folds(frame, cohort, seeds)


# ============================================================ metrics
def metric_arrays(y, p, fold, c90, c80):
    out = dict(auc_pooled=v1.fast_auc(y, p), ap=v1.fast_ap(y, p), brier=float(np.mean((p - y) ** 2)))
    per_fold = [v1.fast_auc(y[fold == k], p[fold == k]) for k in np.unique(fold)]
    out["auc_mean_per_fold"] = np.nanmean(per_fold) if np.isfinite(per_fold).any() else np.nan
    out["auc_within_fold_ranked"] = v1.fast_auc(y, v1.within_fold_rank(p, fold))
    for tag, called in (("R90", c90), ("R80", c80)):
        out.update({f"{k}_{tag}": v for k, v in v1.confusion(y, called).items()})
    return out


METRICS = ["auc_pooled", "auc_mean_per_fold", "auc_within_fold_ranked", "ap", "brier",
           "precision_R90", "recall_R90", "f1_R90", "specificity_R90", "tp_R90", "fp_R90",
           "fn_R90", "tn_R90", "precision_R80", "recall_R80", "f1_R80", "specificity_R80",
           "tp_R80", "fp_R80", "fn_R80", "tn_R80"]


def arrays(pred, frame):
    """Per model: (y, risk[R,n], fold[R,n], call90[R,n], call80[R,n]) aligned to frame."""
    index = pd.MultiIndex.from_frame(frame[KEY])
    out = {}
    for model, part in pred.groupby("model", sort=False):
        reps = [r.set_index(KEY).reindex(index) for _, r in part.groupby("repeat")]
        out[model] = (reps[0].label.to_numpy(bool), np.vstack([r.risk for r in reps]),
                      np.vstack([r.fold for r in reps]),
                      np.vstack([r.call90.to_numpy(bool) for r in reps]),
                      np.vstack([r.call80.to_numpy(bool) for r in reps]))
    return out


def draws_for(frame, iterations, seed=v1.BOOT_SEED):
    rng = np.random.default_rng(seed)
    groups = list(frame.groupby("participant_id", sort=True).indices.values())
    return [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            for _ in range(iterations)]


def boot_model(y, risk, fold, c90, c80, draws):
    warnings.filterwarnings("ignore")
    values = []
    for d in draws:
        reps = [metric_arrays(y[d], r[d], f[d], a[d], b[d]) for r, f, a, b in zip(risk, fold, c90, c80)]
        values.append({m: np.nanmean([rep[m] for rep in reps]) for m in METRICS})
    return pd.DataFrame(values)


def leaderboard(pred, frame, models, jobs, iterations, constant=True):
    data = arrays(pred, frame)
    draws = draws_for(frame, iterations)
    names = [m[0] for m in models if m[0] in data]
    boots = Parallel(n_jobs=jobs)(delayed(boot_model)(*data[n], draws) for n in names)
    boots = dict(zip(names, boots))
    rows = []
    reference_brier = None
    if constant and NAME["constant"] in data:
        y, risk, *_ = data[NAME["constant"]]
        reference_brier = np.mean([np.mean((r - y) ** 2) for r in risk])
    for name, short, features, *_rest in models:
        n_inputs = _rest[-1] if _rest else np.nan
        row = dict(model=name, model_id=short, n_inputs=n_inputs, sessions=len(frame),
                   high_risk=int(frame.label.sum()), participants=frame.participant_id.nunique(),
                   status="ok", repeats=int(pred.repeat.nunique()), bootstrap=iterations)
        if name not in data:
            row["status"] = "not run"
            rows.append(row)
            continue
        y, risk, fold, c90, c80 = data[name]
        per_repeat = pd.DataFrame([metric_arrays(y, r, f, a, b)
                                   for r, f, a, b in zip(risk, fold, c90, c80)])
        for m in METRICS:
            row[f"{m}_mean"] = per_repeat[m].mean()
            row[f"{m}_sd"] = per_repeat[m].std(ddof=1)
            row[f"{m}_ci_low"] = boots[name][m].quantile(.025)
            row[f"{m}_ci_high"] = boots[name][m].quantile(.975)
        if reference_brier is not None:
            row["brier_constant_ref"] = reference_brier
        aucs = [row["auc_pooled_mean"], row["auc_mean_per_fold_mean"], row["auc_within_fold_ranked_mean"]]
        row["auc_disagreement"] = np.nanmax(aucs) - np.nanmin(aucs)
        row["auc_disagreement_flag"] = bool(row["auc_disagreement"] > .05)
        if short in ("lin", "jin", "pre_ssq"):
            slopes = pred[pred.model.eq(name)].platt_slope
            row["platt_fallback_share"] = float((slopes <= 0).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def paired(pred_a, pred_b, frame, pairs, iterations, cohort, label):
    """Paired participant bootstrap of (model_a in pred_a) - (model_b in pred_b)."""
    a_data, b_data = arrays(pred_a, frame), arrays(pred_b, frame)
    draws = draws_for(frame, iterations)

    def stats(entry, index):
        y, risk, _, c90, _ = entry
        return (np.mean([v1.fast_ap(y[index], r[index]) for r in risk]),
                np.nanmean([v1.precision_of(y[index], c[index]) for c in c90]))

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for model_a, model_b in pairs:
            if model_a not in a_data or model_b not in b_data:
                continue
            full = np.arange(len(frame))
            pa, pb = stats(a_data[model_a], full), stats(b_data[model_b], full)
            diffs = np.array([np.subtract(stats(a_data[model_a], d), stats(b_data[model_b], d))
                              for d in draws], float)
            for j, metric in enumerate(("ap", "precision_R90")):
                values = diffs[:, j][~np.isnan(diffs[:, j])]
                rows.append(dict(cohort=cohort, comparison=label, model=model_a, reference=model_b,
                                 metric=metric, model_value=pa[j], reference_value=pb[j],
                                 difference=pa[j] - pb[j], ci_low=np.quantile(values, .025),
                                 ci_high=np.quantile(values, .975),
                                 share_draws_above_zero=float((values > 0).mean()),
                                 valid_draws=len(values)))
    return pd.DataFrame(rows)


def within_game(pred, frame, cohort, iterations):
    rows = []
    data = arrays(pred, frame)
    for game in FOCUS_GAMES:
        mask = frame.game_name.eq(game).to_numpy()
        sub = frame[mask].reset_index(drop=True)
        draws = draws_for(sub, iterations)
        for model, (y, risk, fold, _, _) in data.items():
            y, r, f = y[mask], risk[:, mask], fold[:, mask]
            ranked = np.vstack([v1.within_fold_rank(rr, ff) for rr, ff in zip(r, f)])
            row = dict(cohort=cohort, game=game, model=model, sessions=int(mask.sum()),
                       high_risk=int(y.sum()))
            for tag, scores in (("pooled", r), ("within_fold_ranked", ranked)):
                values = [np.mean([v1.fast_auc(y[d], s[d]) for s in scores]) for d in draws
                          if y[d].any() and not y[d].all()]
                row.update({f"auc_{tag}": np.mean([v1.fast_auc(y, s) for s in scores]),
                            f"auc_{tag}_ci_low": np.quantile(values, .025),
                            f"auc_{tag}_ci_high": np.quantile(values, .975)})
            rows.append(row)
    return pd.DataFrame(rows)


def pr_plot(pred, frame, selected, path, title):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/classification_mpl"))
    sys.path.append(str(ROOT / ".venv/classification_packages"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#8a5a00"]
    rep = pred[pred.repeat.eq(1)]
    fig, ax = plt.subplots(figsize=(9.5, 7), dpi=150)
    others = [m for m in rep.model.unique() if m != GAME_ONLY]
    for i, model in enumerate(others):
        part = rep[rep.model.eq(model)]
        precision, recall, _ = precision_recall_curve(part.label, part.risk)
        ap = average_precision_score(part.label, part.risk)
        ax.step(recall, precision, where="post", color=colors[i % len(colors)],
                ls="-" if i < len(colors) else "--", lw=2.8 if model == selected else 1.3,
                label=f"{model} (AP {ap:.2f})" + ("  <- selected" if model == selected else ""))
    part = rep[rep.model.eq(GAME_ONLY)]
    precision, recall, _ = precision_recall_curve(part.label, part.risk)
    ax.step(recall, precision, where="post", color="#191919", ls="--", lw=2.8,
            label=f"Game only - reference (AP {average_precision_score(part.label, part.risk):.2f})")
    prevalence = part.label.mean()
    ax.axhline(prevalence, color="#9c9c9c", lw=1, ls=":")
    ax.text(.01, prevalence + .01, f"prevalence {prevalence:.2f}", fontsize=8, color="#666666")
    ax.axvline(.9, color="#cccccc", lw=1)
    ax.text(.905, .02, "recall 0.90", fontsize=8, color="#666666", rotation=90)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.02), title=title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#eeeeee", lw=.6)
    ax.legend(frameon=False, fontsize=7.2, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ============================================================ main
def main(repeats=10, seed=42, iterations=2000, jobs=14, quick=False, reuse_oof=False):
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    failures = []
    seeds = list(range(seed, seed + repeats))
    sessions = ssq_scoring.build_sessions_with_kennedy()
    log("STEP 1: label verification")
    verification = verify_labels(sessions)
    log(verification[["check", "observed", "passed"]].to_string(index=False))
    failures += [f"label check failed: {c}" for c in verification.check[~verification.passed]]

    log("\nSTEP 2: features from the first W seconds only")
    frames, jin_windows, audit = assemble(jobs)
    log(audit[audit.passed.notna()][["feature_set", "window_s", "max_abs_difference", "passed"]]
        .to_string(index=False))
    failures += [f"feature audit failed: {f}" for f in audit.feature_set[audit.passed.eq(False)]]

    f60, slots60 = frames[60]
    f180, slots180 = frames[180]
    c111 = f60[f60.in_111].reset_index(drop=True).assign(label=lambda d: d.high_risk)
    c120 = f60[f60.cohort.eq("complete")].reset_index(drop=True).assign(label=lambda d: d.high_risk)
    common = f60.in_111 & f60.in_180
    c110_60 = f60[common].reset_index(drop=True).assign(label=lambda d: d.high_risk)
    c110_180 = f180[f180.in_111 & f180.in_180].reset_index(drop=True).assign(label=lambda d: d.high_risk)
    c120_180 = f180[f180.cohort.eq("complete")].reset_index(drop=True).assign(label=lambda d: d.high_risk)
    assert (len(c111), len(c120), len(c110_60), len(c110_180), len(c120_180)) == (111, 120, 110, 110, 120)
    second = c111[c111.session_number.eq(2)].reset_index(drop=True)

    log("\nSTEP 3: folds (StratifiedGroupKFold 5, seeds %d-%d)" % (seeds[0], seeds[-1]))
    folds111, folds120 = make_folds(c111, "111", seeds), make_folds(c120, "120", seeds)
    folds = pd.concat([folds111, folds120], ignore_index=True)
    folds.to_csv(OUT / "folds.csv", index=False)
    log(folds.groupby(["cohort", "repeat", "fold"]).high_risk.sum().unstack("fold").to_string())
    leak = int(folds.groupby(["cohort", "repeat", "participant_id"]).fold.nunique().gt(1).sum())
    if leak:
        failures.append(f"{leak} participants appear in more than one test fold")

    full = [(m[0], m[1], m[2]) for m in MODELS if not (quick and m[1] == "jin")]
    no_m2 = [(m[0], m[1], m[2]) for m in MODELS if not m[3] and not (quick and m[1] == "jin")]
    sens = [(m[0], m[1], m[2]) for m in MODELS if m[1] in SENSITIVITY_MODELS]
    reduced = [m for m in full if m[1] in REDUCED_MODELS]
    reduced_no_m2 = [m for m in no_m2 if m[1] in REDUCED_MODELS]
    short_repeats = min(REDUCED_REPEATS, repeats)
    analyses = [
        ("111@60", c111, slots60, folds111, full, "high_risk", 60, repeats),
        ("120@60", c120, slots60, folds120, no_m2, "high_risk", 60, repeats),
        ("110@60", c110_60, slots60, folds111, reduced, "high_risk", 60, short_repeats),
        ("110@180", c110_180, slots180, folds111, reduced, "high_risk", 180, short_repeats),
        ("120@180", c120_180, slots180, folds120, reduced_no_m2, "high_risk", 180, short_repeats),
        ("second@60", second, slots60, folds111, [(m[0], m[1], m[2]) for m in SECOND_MODELS],
         "high_risk", 60, repeats),
    ]
    for cut in (20, 40):
        column = f"high_risk_gt{cut}"
        c111[column] = c111.post_ssq_total.gt(cut).astype(int)
        analyses.append((f"111@60 cutoff>{cut}", c111, slots60, folds111, sens, column, 60,
                         short_repeats))
    tasks = []
    for name, frame, slot_cols, fold_table, models, label, window, max_repeat in analyses:
        sub = fold_table.merge(frame[KEY], on=KEY)
        for repeat, assignment in sub.groupby("repeat"):
            if repeat > max_repeat:
                continue
            for model in models:
                windows = jin_windows[window] if model[2] == ["JIN"] else None
                tasks.append((name, frame, slot_cols, assignment, model, label, windows))
    reused = {}
    if reuse_oof and (OUT / "oof_predictions.csv").exists():
        old = pd.read_csv(OUT / "oof_predictions.csv", float_precision="round_trip")
        groups = old.groupby(["analysis", "repeat", "model"], sort=False).indices
        for i, task in enumerate(tasks):
            key = (task[0], int(task[3].repeat.iloc[0]), task[4][0])
            if key in groups:
                reused[i] = old.iloc[groups[key]].reset_index(drop=True)
        log(f"  reusing {len(reused)} of {len(tasks)} fitted tasks from oof_predictions.csv")
    # Heavy (Jin, Lin) tasks first for better load balance; results keep task order.
    order = sorted((i for i in range(len(tasks)) if i not in reused),
                   key=lambda i: (tasks[i][4][1] not in ("jin", "lin"), "180" not in tasks[i][0], i))
    log(f"\nFitting {len(order)} analysis x repeat x model tasks on {jobs} workers ...")
    results = Parallel(n_jobs=jobs, verbose=0)(delayed(run_task)(*tasks[i]) for i in order)
    by_task = dict(zip(order, results)) | reused
    pred = pd.concat([by_task[i] for i in range(len(tasks))], ignore_index=True)
    pred.to_csv(OUT / "oof_predictions.csv", index=False)
    log(f"  fitted in {time.time() - started:.0f} s")

    def p(name):
        return pred[pred.analysis.eq(name)]

    def p_short(name, models=REDUCED_MODELS):
        part = p(name)
        return part[part.repeat.le(short_repeats) & part.model_id.isin(models)]

    meta_full = [(m[0], m[1], m[2], m[4]) for m in MODELS]
    meta_no_m2 = [(m[0], m[1], m[2], m[4]) for m in MODELS if not m[3]]
    meta_reduced = [m for m in meta_full if m[1] in REDUCED_MODELS]
    meta_reduced_no_m2 = [m for m in meta_no_m2 if m[1] in REDUCED_MODELS]
    boards = {}
    log("\nLeaderboards with bootstrap CIs ...")
    for name, frame, meta in (("111@60", c111, meta_full), ("120@60", c120, meta_no_m2)):
        boards[name] = leaderboard(p(name), frame, meta, jobs, iterations)
    # Reduced design for the window comparison: 5 repeats, 1000 resamples, 4 models.
    for name, part, frame, meta in (
            ("110@60", p("110@60"), c110_60, meta_reduced),
            ("110@180", p("110@180"), c110_180, meta_reduced),
            ("120@60 reduced", p_short("120@60"), c120, meta_reduced_no_m2),
            ("120@180", p("120@180"), c120_180, meta_reduced_no_m2)):
        boards[name] = leaderboard(part, frame, meta, jobs, REDUCED_BOOT, constant=False)
    boards["111@60"].to_csv(OUT / "leaderboard_111.csv", index=False)
    boards["120@60"].to_csv(OUT / "leaderboard_120.csv", index=False)

    # ---- window comparison
    window_rows = []
    for cohort, (a, b) in {"110 (111 minus 1 lost at 180 s)": ("110@60", "110@180"),
                           "120 complete": ("120@60 reduced", "120@180")}.items():
        for name, w in ((a, 60), (b, 180)):
            board = boards[name]
            keep = ["model", "status", "ap_mean", "ap_sd", "ap_ci_low", "ap_ci_high",
                    "auc_pooled_mean", "auc_within_fold_ranked_mean", "precision_R90_mean",
                    "precision_R90_sd", "precision_R90_ci_low", "precision_R90_ci_high",
                    "recall_R90_mean", "fp_R90_mean", "precision_R80_mean", "recall_R80_mean"]
            window_rows.append(board[board.status.eq("ok")].reindex(columns=keep).assign(
                cohort=cohort, window_s=w, repeats=short_repeats, bootstrap=REDUCED_BOOT))
    window_table = pd.concat(window_rows, ignore_index=True)
    lost = f60[f60.in_111 & ~f60.in_180][KEY + ["game_name", "post_ssq_total", "high_risk", "cohort"]]
    lost_note = "; ".join(f"{r.participant_id} s{r.session_number} {r.game_name} "
                          f"(Kennedy post-SSQ {r.post_ssq_total:.2f}, high_risk={r.high_risk})"
                          for r in lost.itertuples())
    window_table["sessions_lost_at_180s"] = lost_note
    window_table.to_csv(OUT / "window_comparison.csv", index=False)
    window_pairs = pd.concat([
        paired(p("110@180"), p("110@60"), c110_60,
               [(m, m) for m in (B5_NAME, M2_NAME, GAME_ONLY, NAME["combined"])],
               REDUCED_BOOT, "110", "window 180 s - 60 s (5 repeats, 1000 resamples)"),
        paired(p("120@180"), p_short("120@60"), c120, [(GAME_ONLY, GAME_ONLY)], REDUCED_BOOT,
               "120", "window 180 s - 60 s (5 repeats, 1000 resamples)"),
    ], ignore_index=True)
    b5_gain = window_pairs[(window_pairs.cohort == "110") & (window_pairs.model == B5_NAME)
                           & (window_pairs.metric == "precision_R90")].iloc[0]
    use_180 = bool(b5_gain.ci_low > 0)
    window = 180 if use_180 else 60
    decision = (f"B5 precision@R90 change 180-60 = {b5_gain.difference:+.3f} "
                f"(95% CI {b5_gain.ci_low:+.3f} to {b5_gain.ci_high:+.3f}); "
                + ("CI above 0 -> switch to 180 s." if use_180 else
                   "CI not above 0 -> keep 60 s (earlier warning)."))

    # ---- selection on the chosen window
    chosen_name = "110@180" if use_180 else "111@60"
    chosen_frame = c110_180 if use_180 else c111
    board = boards[chosen_name]
    selection = v1.select(board)
    selection.update(window_s=window, cohort=chosen_name, previous_selection=B5_NAME,
                     changed_from_v1=selection["selected"] != B5_NAME,
                     literature_mathematical_baseline=M2_NAME, window_decision=decision)
    pd.DataFrame([selection]).to_csv(OUT / "selection.csv", index=False)
    selected = selection["selected"]
    chosen_pred = p(chosen_name)

    # ---- paired differences and within-game
    refs = [GAME_ONLY, B5_NAME]
    pairs = [paired(chosen_pred, chosen_pred, chosen_frame,
                    [(m, r) for r in refs for m in chosen_pred.model.unique() if m != r],
                    iterations, chosen_name, "model - reference"),
             paired(p("120@60"), p("120@60"), c120,
                    [(m, GAME_ONLY) for m in p("120@60").model.unique() if m != GAME_ONLY],
                    iterations, "120@60", "model - reference"),
             window_pairs]
    within = pd.concat([within_game(chosen_pred, chosen_frame, chosen_name, iterations),
                        within_game(p("120@60"), c120, "120@60", iterations)], ignore_index=True)
    within.to_csv(OUT / "within_game.csv", index=False)

    # ---- second sessions
    second_board = leaderboard(p("second@60"), second, [(m[0], m[1], m[2], m[4]) for m in SECOND_MODELS],
                               jobs, iterations, constant=False)
    second_board.insert(0, "analysis", f"second sessions only, exploratory: n = {len(second)} "
                                       f"({int(second.label.sum())} high-risk)")
    second_board.insert(1, "subset", "all second sessions")
    pairing_rows, pairing_pairs = [second_board], []
    prev_pairs = [(NAME["B5_prev"], NAME["B5"]), (NAME["B5_prev"], GAME_ONLY),
                  (NAME["prev"], GAME_ONLY), (NAME["prev"], NAME["pairing_order"])]
    for group, label in ((1, "Cooking + Beat Saber pairing"), (2, "Forklift + Medal of Honor pairing")):
        sub = second[second.group.eq(group)].reset_index(drop=True)
        sp = p("second@60")
        sp = sp[sp.group.eq(group)]
        b = leaderboard(sp, sub, [(m[0], m[1], m[2], m[4]) for m in SECOND_MODELS], jobs,
                        iterations, constant=False)
        b.insert(0, "analysis", f"second sessions only, exploratory: n = {len(sub)} "
                                f"({int(sub.label.sum())} high-risk)")
        b.insert(1, "subset", label)
        pairing_rows.append(b)
        pairing_pairs.append(paired(sp, sp, sub, prev_pairs, iterations, f"second@60 | {label}",
                                    "model - reference"))
    pd.concat(pairing_rows, ignore_index=True).to_csv(OUT / "second_session.csv", index=False)
    pairs.append(paired(p("second@60"), p("second@60"), second,
                        prev_pairs + [(NAME["B5"], GAME_ONLY)], iterations, "second@60",
                        "model - reference"))
    pairs += pairing_pairs
    pd.concat(pairs, ignore_index=True).to_csv(OUT / "paired_differences.csv", index=False)

    # ---- sensitivity
    sens_rows = []
    for cut, name in ((30, "111@60"), (20, "111@60 cutoff>20"), (40, "111@60 cutoff>40")):
        frame = c111.assign(label=c111.post_ssq_total.gt(cut).astype(int))
        meta = [(m[0], m[1], m[2], m[4]) for m in MODELS if m[1] in SENSITIVITY_MODELS]
        b = leaderboard(p_short(name, SENSITIVITY_MODELS), frame, meta, jobs, REDUCED_BOOT,
                        constant=False)
        sens_rows.append(b.assign(cutoff=f"post-SSQ > {cut}", repeats=short_repeats,
                                  bootstrap=REDUCED_BOOT, note=(
            "folds stratified by the > 30 label" if cut != 30 else
            "main label; first 5 repeats of the main predictions")))
    sens = pd.concat(sens_rows, ignore_index=True)
    sens.reindex(columns=["cutoff", "model", "sessions", "high_risk", "ap_mean", "ap_sd", "ap_ci_low",
                          "ap_ci_high", "precision_R90_mean", "precision_R90_sd",
                          "precision_R90_ci_low", "precision_R90_ci_high", "recall_R90_mean",
                          "repeats", "bootstrap", "note"]).to_csv(OUT / "sensitivity_threshold.csv",
                                                                   index=False)
    shared = [m[0] for m in MODELS if not m[3]]
    cohort_cmp = pd.concat([boards["111@60"].assign(cohort="111"), boards["120@60"].assign(cohort="120")])
    cohort_cmp = cohort_cmp[cohort_cmp.model.isin(shared)].reindex(columns=[
        "cohort", "model", "sessions", "high_risk", "ap_mean", "ap_ci_low", "ap_ci_high",
        "precision_R90_mean", "precision_R90_ci_low", "precision_R90_ci_high", "recall_R90_mean"])
    composition = pd.concat([c111.assign(cohort="111"), c120.assign(cohort="120")]).groupby(
        ["cohort", "game_name"]).label.agg(["size", "sum"]).reset_index()
    cohort_cmp.to_csv(OUT / "sensitivity_cohort.csv", index=False)
    composition.to_csv(OUT / "cohort_game_composition.csv", index=False)

    # ---- freeze
    final = chosen_pred[chosen_pred.model.eq(selected) & chosen_pred.repeat.eq(1)]
    final = final.set_index(KEY).reindex(pd.MultiIndex.from_frame(chosen_frame[KEY])).reset_index()
    final.rename(columns={"session_number": "session", "game_name": "game"})[
        ["participant_id", "session", "game", "risk", "label", "fold"]].to_csv(
        OUT / "final_baseline_risk_scores.csv", index=False)
    per_fold = []
    for (repeat, fold), part in chosen_pred[chosen_pred.model.eq(selected)].groupby(["repeat", "fold"]):
        per_fold.append(dict(model=selected, repeat=repeat, fold=fold, sessions=len(part),
                             **v1.confusion(part.label.to_numpy(bool), part.call90.to_numpy(bool)),
                             threshold_R90=part.thr90.iloc[0]))
    pd.DataFrame(per_fold).to_csv(OUT / "selected_per_fold_confusion_R90.csv", index=False)
    pr_plot(chosen_pred, chosen_frame, selected, OUT / "pr_curves.png",
            f"Out-of-fold precision-recall, {len(chosen_frame)} sessions at {window} s, "
            "Kennedy label (repeat 1, seed 42)")
    assert abs(v1.fast_ap(final.label, final.risk) - average_precision_score(final.label, final.risk)) < 1e-12

    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        cols = ["model", "ap_mean", "ap_sd", "ap_ci_low", "ap_ci_high", "auc_pooled_mean",
                "precision_R90_mean", "precision_R90_ci_low", "precision_R90_ci_high",
                "recall_R90_mean", "fp_R90_mean"]
        log(f"\n111 LEADERBOARD (60 s, {repeats} repeats, sorted by AP):")
        log(boards["111@60"].sort_values("ap_mean", ascending=False)[cols].to_string(index=False))
        log("\n120 LEADERBOARD (60 s):")
        log(boards["120@60"].sort_values("ap_mean", ascending=False)[cols].to_string(index=False))
        log(f"\nSELECTED BASELINE: {selected}\n  {selection['reason']}")
        log(f"WINDOW DECISION: {decision}")
        log("\nSECOND SESSIONS (exploratory):")
        sb = pd.read_csv(OUT / "second_session.csv")
        log(sb[["subset", "model", "ap_mean", "ap_ci_low", "ap_ci_high", "precision_R90_mean",
                "recall_R90_mean", "precision_R80_mean", "recall_R80_mean"]].to_string(index=False))
        log("\nFAILED CHECKS: " + ("none" if not failures else "; ".join(failures)))
    pd.Series(failures or ["none"], name="failed_checks").to_csv(OUT / "failed_checks.csv", index=False)
    log(f"\nDone in {time.time() - started:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--jobs", type=int, default=14)
    parser.add_argument("--quick", action="store_true",
                        help="development check only: skip the slow Jin row")
    parser.add_argument("--reuse-oof", action="store_true",
                        help="reuse fitted fold predictions from v2/oof_predictions.csv")
    args = parser.parse_args()
    main(args.repeats, args.seed, args.bootstrap, args.jobs, args.quick, args.reuse_oof)
