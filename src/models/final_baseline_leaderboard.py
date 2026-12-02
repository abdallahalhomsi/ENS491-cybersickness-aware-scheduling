"""Final cybersickness baseline: matched leaderboard on Kennedy-scored labels.

Produces everything in results/final_baseline/ (see FINAL_BASELINE.md):
  label_comparison.csv, folds.csv, leaderboard_111.csv, leaderboard_120.csv,
  within_game.csv, paired_differences.csv, second_session.csv,
  appendix_legacy_label.csv, selection.csv, final_baseline_risk_scores.csv,
  oof_predictions.csv, pr_curves.png
and rewrites data/processed/questset_sessions_with_ssq_kennedy.csv.

Design (all fixed before results were seen):
- Label: Kennedy (1993) post-SSQ total > 30 (src/data/ssq_scoring.py).
- Outer CV: StratifiedGroupKFold(5, shuffle) by participant, stratified by label,
  repeated with seeds seed..seed+repeats-1.
- Every row: median impute -> standardise -> logistic regression
  (class_weight="balanced"). C in {0.01, 0.1, 1} chosen by inner grouped CV
  (StratifiedGroupKFold(4)) average precision; ties -> smaller C.
- Platt calibration fitted on the inner out-of-fold scores. The slope is
  constrained to be non-negative; a negative fitted slope (a sign flip learned
  from noise) falls back to the training prevalence.
- Thresholds from inner calibrated out-of-fold scores: R90 / R80 = highest
  threshold with recall >= 0.90 / 0.80.
- Session duration is never used.

Run from the repository root:
  python -B src/models/final_baseline_leaderboard.py [--cohort all|111|120]
                                                      [--repeats 5] [--seed 42]
"""
import argparse
import os
import sys
import time
import warnings
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "src", ROOT / "src/models"):
    sys.path.insert(0, str(path))

import evaluate_lin_baselines as lin  # noqa: E402  (reduced Lin Eq. 3 queue)
from evaluate_svc_baseline import ACCEL, OUTPUT as SVC_OUTPUT, POSE  # noqa: E402
from evaluate_svc_network import FAMILIES as NETWORK_FAMILIES  # noqa: E402
from src.data import ssq_scoring  # noqa: E402
from src.features.build_second_generation_features import (  # noqa: E402
    extract_base_features, resample_movement,
)

OUT = ROOT / "results/final_baseline"
CACHE = OUT / "cache"
RAW = ROOT / "data/raw/Questset"
KEY = ["participant_id", "session_number"]
NETWORK = [f for features in NETWORK_FAMILIES.values() for f in features]
GAME = ["game_beat", "game_cooking", "game_forklift", "game_medal"]
GAMES = {"Beat Saber": "game_beat", "Cooking Simulator": "game_cooking",
         "Forklift Simulator": "game_forklift", "Medal of Honor": "game_medal"}
FOCUS_GAMES = ("Cooking Simulator", "Forklift Simulator")
M2 = ["accumulated"]
C_GRID = (0.01, 0.1, 1.0)
LIN_DRAIN_QUANTILES = (None, 0.10, 0.25, 0.50, 0.75, 0.90)  # None = no drain
BOOT = 1000
BOOT_SEED = 42
INNER_SPLITS = 4

# name, short id, features, needs M2/M4, number of input variables (game = 1)
MODELS = [
    ("Constant (training prevalence)", "constant", [], False, 0),
    ("Game only", "game", GAME, False, 1),
    ("Pre-SSQ only", "pre_ssq", ["pre_ssq_total"], False, 1),
    ("Acceleration only (B2)", "acc_B2", ACCEL, False, 3),
    ("Network only", "network", NETWORK, False, len(NETWORK)),
    ("Lin queue (best variant: drain chosen in inner CV)", "lin", ["LIN"], False, 1),
    ("Jin", "jin", None, False, np.nan),
    ("M2 (Irmak accumulated gravity conflict)", "M2", M2, True, 1),
    ("M4 (Hill + double-lag on conflict)", "M4", ["M4"], True, 1),
    ("B5 (acceleration + M2)", "B5", ACCEL + M2, True, 4),
    ("Game + acceleration", "game_acc", GAME + ACCEL, False, 4),
    ("Game + B5", "game_B5", GAME + ACCEL + M2, True, 5),
    ("Combined LR (acceleration + M2 + network)", "combined", ACCEL + M2 + NETWORK, True,
     3 + 1 + len(NETWORK)),
]
JIN_NOTE = ("not available: the repository has no runnable Jin implementation "
            "(see results/svc_baseline/implementation_notes.md); not reimplemented")
SECOND_SESSION_MODELS = [
    ("Game only", "game", GAME, 1),
    ("Game pairing / order only", "pairing_order", ["pairing_forklift_moh", "fast_game_first"], 2),
    ("B5 (acceleration + M2)", "B5", ACCEL + M2, 4),
    ("Previous-session Kennedy post-SSQ only", "prev", ["previous_post_ssq_total"], 1),
    ("B5 + previous-session post-SSQ", "B5_prev", ACCEL + M2 + ["previous_post_ssq_total"], 5),
]


# ------------------------------------------------------------------ fast metrics
def fast_auc(y, s):
    y = np.asarray(y, bool)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return np.nan
    ranks = rankdata(s)
    return (ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def fast_ap(y, s):
    """Average precision with sklearn's step-function definition (ties grouped)."""
    y = np.asarray(y, float)
    order = np.argsort(-np.asarray(s, float), kind="mergesort")
    y, s = y[order], np.asarray(s, float)[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps = np.cumsum(y)[last]
    if tps[-1] == 0:
        return np.nan
    precision = tps / (last + 1)
    recall = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def ratio(a, b):
    return a / b if b else np.nan


def confusion(y, called):
    y, called = np.asarray(y, bool), np.asarray(called, bool)
    tp, fp = int((y & called).sum()), int((~y & called).sum())
    fn, tn = int((y & ~called).sum()), int((~y & ~called).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), specificity=ratio(tn, tn + fp),
                f1=ratio(2 * tp, 2 * tp + fp + fn))


def recall_threshold(y, p, target):
    """Highest threshold whose recall on (y, p) is at least `target`."""
    positives = np.sort(np.asarray(p)[np.asarray(y, bool)])[::-1]
    return positives[int(ceil(target * len(positives))) - 1]


# ------------------------------------------------------------------ data
def acceleration_features(sessions):
    """First-minute acceleration summaries with the existing extractor, as in
    evaluate_svc_baseline.reconstruct_all (cached)."""
    cache = CACHE / "acceleration_60s.csv"
    if cache.exists():
        cached = pd.read_csv(cache)
        if set(map(tuple, cached[KEY].to_numpy())) >= set(map(tuple, sessions[KEY].to_numpy())):
            return cached
    rows = []
    for row in sessions.itertuples():
        folder = "Complete data" if row.cohort == "complete" else "Incomplete data"
        pose = pd.read_csv(RAW / folder / row.movement_filepath, usecols=POSE)[POSE]
        minute = pose[pose.time.between(0., 60.)]
        values = dict(participant_id=row.participant_id, session_number=row.session_number)
        try:
            legacy = extract_base_features(resample_movement(minute))
            values.update({c: legacy[c.removeprefix("1min_")] for c in ACCEL})
        except Exception as error:  # noqa: BLE001 - record and impute later
            print(f"  acceleration unavailable for {row.participant_id} s{row.session_number}: {error}")
            values.update({c: np.nan for c in ACCEL})
        rows.append(values)
    frame = pd.DataFrame(rows)
    frame.to_csv(cache, index=False)
    return frame


def lin_slots(sessions):
    """Per-second normalised yaw/pitch inputs of the reduced Lin queue (cached)."""
    cache = CACHE / "lin_slots_60s.csv"
    if cache.exists():
        cached = pd.read_csv(cache)
        if set(map(tuple, cached[KEY].to_numpy())) >= set(map(tuple, sessions[KEY].to_numpy())):
            return cached
    rows = []
    for row in sessions.itertuples():
        folder = "Complete data" if row.cohort == "complete" else "Incomplete data"
        trace = pd.read_csv(RAW / folder / row.movement_filepath,
                            usecols=["time", *lin.POSITION, *lin.QUATERNION])
        try:
            slots = lin.prepare_trace(trace, 0.)[0]
        except lin.TraceCoverageError:
            slots = np.full(int(lin.WINDOW), np.nan)
        rows.append(dict(participant_id=row.participant_id, session_number=row.session_number,
                         **{f"slot_{i:02d}": v for i, v in enumerate(slots)}))
    frame = pd.DataFrame(rows)
    frame.to_csv(cache, index=False)
    return frame


def assemble():
    sessions = ssq_scoring.main()  # rewrites data/processed/questset_sessions_with_ssq_kennedy.csv
    sessions = sessions[sessions.post_ssq_total.notna()].copy()
    conflict = pd.read_csv(SVC_OUTPUT / "session_conflict_scores.csv")
    conflict = conflict[conflict.window_s.eq(60)]
    assert len(conflict) == 111
    sessions["in_111"] = sessions.set_index(KEY).index.isin(conflict.set_index(KEY).index)
    sessions = sessions.merge(conflict[KEY + M2 + ACCEL].rename(
        columns={c: "cached_" + c for c in ACCEL}), on=KEY, how="left", validate="one_to_one")
    m4 = pd.read_csv(ROOT / "results/mathematical_baseline_development/scores.csv")
    m4 = m4[m4.window_s.eq(60)]
    sessions = sessions.merge(m4[KEY + ["M4", "M1"]], on=KEY, how="left", validate="one_to_one")
    traffic = pd.read_csv(ROOT / "results/svc_network_extension/first_minute_traffic.csv")
    sessions = sessions.merge(traffic[KEY + NETWORK], on=KEY, how="left", validate="one_to_one")
    needed = sessions[sessions.cohort.eq("complete") | sessions.in_111]
    CACHE.mkdir(parents=True, exist_ok=True)
    sessions = sessions.merge(acceleration_features(needed), on=KEY, how="left",
                              validate="one_to_one")
    in111 = sessions[sessions.in_111]
    np.testing.assert_allclose(in111[ACCEL].to_numpy(), in111[["cached_" + c for c in ACCEL]].to_numpy(),
                               rtol=0, atol=1e-9, err_msg="acceleration does not match cache")
    slots = lin_slots(needed)
    sessions = sessions.merge(slots, on=KEY, how="left", validate="one_to_one")
    slot_cols = [c for c in sessions.columns if c.startswith("slot_")]
    no_drain = lin.queue_states(np.nan_to_num(sessions[slot_cols].to_numpy()), 0.)[:, -1]
    no_drain[sessions[slot_cols].isna().any(axis=1).to_numpy()] = np.nan
    check = sessions.M1.notna() & sessions.in_111
    np.testing.assert_allclose(no_drain[check], sessions.M1[check], rtol=0, atol=1e-9,
                               err_msg="Lin no-drain score does not match cached M1")
    for game, column in GAMES.items():
        sessions[column] = sessions.game_name.eq(game).astype(float)
    sessions["pairing_forklift_moh"] = sessions.group.eq(2).astype(float)
    sessions["fast_game_first"] = sessions.order.eq(2).astype(float)
    return sessions.sort_values(KEY).reset_index(drop=True), slot_cols


def cohort_frames(sessions, which):
    frames = {}
    if which in ("all", "111"):
        frames["111"] = sessions[sessions.in_111].reset_index(drop=True)
        assert len(frames["111"]) == 111
    if which in ("all", "120"):
        frames["120"] = sessions[sessions.cohort.eq("complete")].reset_index(drop=True)
        assert len(frames["120"]) == 120
    return frames


def label_comparison(sessions):
    rows = []
    cohorts = {"120 complete": sessions[sessions.cohort.eq("complete")],
               "111 vestibular-eligible": sessions[sessions.in_111]}
    for cohort, frame in cohorts.items():
        for game, part in [("all games", frame)] + list(frame.groupby("game_name")):
            rows.append(dict(
                cohort=cohort, game=game, sessions=len(part),
                legacy_high_risk=int(part.high_risk_legacy.sum()),
                kennedy_high_risk=int(part.high_risk.sum()),
                flips_low_to_high=int((part.high_risk.eq(1) & part.high_risk_legacy.eq(0)).sum()),
                flips_high_to_low=int((part.high_risk.eq(0) & part.high_risk_legacy.eq(1)).sum())))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "label_comparison.csv", index=False)
    return table


# ------------------------------------------------------------------ folds
def make_folds(frame, cohort, seeds):
    rows = []
    for repeat, seed in enumerate(seeds, start=1):
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        fold = np.empty(len(frame), int)
        for k, (train, test) in enumerate(
                splitter.split(frame, frame.high_risk, frame.participant_id), start=1):
            assert not set(frame.participant_id.iloc[train]) & set(frame.participant_id.iloc[test])
            fold[test] = k
        rows.append(frame[KEY + ["game_name", "high_risk"]].assign(
            cohort=cohort, repeat=repeat, seed=seed, fold=fold))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------ model fitting
def design(frame, features, drain=None, slot_cols=None):
    if features == ["LIN"]:
        slots = frame[slot_cols].to_numpy()
        missing = np.isnan(slots).any(axis=1)
        value = lin.queue_states(np.nan_to_num(slots), drain or 0.)[:, -1]
        value[missing] = np.nan
        return value[:, None]
    return frame[features].to_numpy(float)


def logistic(c):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=c, class_weight="balanced", max_iter=5000))


def platt(raw, y):
    """Platt scaling on logit(raw) with a non-negative slope."""
    x = logit(np.clip(raw, 1e-7, 1 - 1e-7)).reshape(-1, 1)
    model = LogisticRegression(C=1.0, max_iter=5000).fit(x, y)
    slope, intercept = float(model.coef_[0, 0]), float(model.intercept_[0])
    prevalence = float(np.mean(y))
    if slope <= 0:
        return (lambda r: np.full(len(r), prevalence)), slope
    return (lambda r: expit(slope * logit(np.clip(r, 1e-7, 1 - 1e-7)) + intercept)), slope


def fit_fold(train, test, features, seed, slot_cols):
    y = train.label.to_numpy(int)
    if not features:
        prevalence = y.mean()
        return dict(risk=np.full(len(test), prevalence), thr90=prevalence, thr80=prevalence,
                    c=np.nan, variant="", slope=np.nan)
    inner = list(StratifiedGroupKFold(INNER_SPLITS, shuffle=True, random_state=seed).split(
        train, y, train.participant_id))
    variants = [None]
    if features == ["LIN"]:
        all_slots = train[slot_cols].to_numpy()
        valid = all_slots[~np.isnan(all_slots).any(axis=1)]
        variants = [(q, 0. if q is None else float(np.quantile(valid, q)))
                    for q in LIN_DRAIN_QUANTILES]
    best = None
    for v_index, variant in enumerate(variants):
        drain = variant[1] if variant else None
        x_train = design(train, features, drain, slot_cols)
        for c in C_GRID:
            oof = np.empty(len(train))
            for fit, valid in inner:
                oof[valid] = logistic(c).fit(x_train[fit], y[fit]).predict_proba(
                    x_train[valid])[:, 1]
            score = fast_ap(y, oof)
            # Ties keep the earlier (simpler variant / smaller C) candidate.
            if best is None or score > best[0] + 1e-12:
                best = (score, c, variant, oof, x_train)
    _, c, variant, oof, x_train = best
    drain = variant[1] if variant else None
    model = logistic(c).fit(x_train, y)
    raw_test = model.predict_proba(design(test, features, drain, slot_cols))[:, 1]
    calibrate, slope = platt(oof, y)
    inner_risk = calibrate(oof)
    return dict(risk=calibrate(raw_test), thr90=recall_threshold(y, inner_risk, .90),
                thr80=recall_threshold(y, inner_risk, .80), c=c, slope=slope,
                variant="" if not variant else ("no drain" if variant[0] is None
                                                else f"drain q{variant[0]:.2f}"))


def run_models(frame, folds, models, label_column, slot_cols, tag):
    """Out-of-fold predictions for every repeat x model x outer fold."""
    rows = []
    data = frame.assign(label=frame[label_column].astype(int))
    for repeat, assignment in folds.groupby("repeat"):
        seed = int(assignment.seed.iloc[0])
        fold_of = assignment.set_index(KEY).fold.reindex(pd.MultiIndex.from_frame(data[KEY]))
        assert fold_of.notna().all()
        data["fold"] = fold_of.to_numpy()
        for name, short, features in models:
            for k in sorted(data.fold.unique()):
                train, test = data[data.fold.ne(k)], data[data.fold.eq(k)]
                assert not set(train.participant_id) & set(test.participant_id)
                result = fit_fold(train, test, features, seed, slot_cols)
                rows.append(test[KEY + ["game_name", "label", "fold"]].assign(
                    analysis=tag, repeat=repeat, seed=seed, model=name, model_id=short,
                    risk=result["risk"], call90=result["risk"] >= result["thr90"],
                    call80=result["risk"] >= result["thr80"], thr90=result["thr90"],
                    thr80=result["thr80"], chosen_c=result["c"], variant=result["variant"],
                    platt_slope=result["slope"]))
        print(f"  [{tag}] repeat {repeat} done", flush=True)
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------ summaries
def repeat_metrics(pred):
    y, p, fold = pred.label.to_numpy(bool), pred.risk.to_numpy(), pred.fold.to_numpy()
    per_fold = [fast_auc(y[fold == k], p[fold == k]) for k in np.unique(fold)]
    ranked = within_fold_rank(p, fold)
    out = dict(auc_pooled=fast_auc(y, p), auc_mean_per_fold=np.nanmean(per_fold),
               auc_within_fold_ranked=fast_auc(y, ranked), ap=fast_ap(y, p),
               brier=float(np.mean((p - y) ** 2)))
    for r in ("90", "80"):
        out.update({f"{k}_R{r}": v for k, v in confusion(y, pred[f"call{r}"]).items()})
    return out


METRIC_ORDER = ["auc_pooled", "auc_mean_per_fold", "auc_within_fold_ranked", "ap", "brier",
                "brier_constant_ref", "precision_R90", "recall_R90", "f1_R90", "specificity_R90",
                "tp_R90", "fp_R90", "fn_R90", "tn_R90", "precision_R80", "recall_R80", "f1_R80",
                "specificity_R80", "tp_R80", "fp_R80", "fn_R80", "tn_R80"]


def leaderboard(pred, frame, models_meta, constant_id="constant"):
    per_repeat = []
    for (model, repeat), part in pred.groupby(["model", "repeat"], sort=False):
        per_repeat.append(dict(model=model, repeat=repeat, **repeat_metrics(part)))
    per_repeat = pd.DataFrame(per_repeat)
    if constant_id is not None:
        ref = per_repeat[per_repeat.model.eq(models_meta[constant_id]["name"])].set_index(
            "repeat").brier
        per_repeat["brier_constant_ref"] = per_repeat.repeat.map(ref)
    rows = []
    for meta in models_meta.values():
        row = dict(model=meta["name"], model_id=meta["id"], n_inputs=meta["n_inputs"],
                   sessions=len(frame), high_risk=int(frame.high_risk.sum()),
                   participants=frame.participant_id.nunique(), status="ok")
        if meta["features"] is None:
            row["status"] = JIN_NOTE
            rows.append(row)
            continue
        if meta["features"]:
            usable = (frame[meta["features"]].notna().all(axis=1) if meta["features"] != ["LIN"]
                      else frame[[c for c in frame.columns if c.startswith("slot_")]].notna().all(axis=1))
            row["feature_coverage"] = float(usable.mean())
        part = per_repeat[per_repeat.model.eq(meta["name"])]
        for metric in METRIC_ORDER:
            if metric in part:
                row[f"{metric}_mean"] = part[metric].mean()
                row[f"{metric}_sd"] = part[metric].std(ddof=1)
        aucs = [row.get(f"{m}_mean", np.nan) for m in
                ("auc_pooled", "auc_mean_per_fold", "auc_within_fold_ranked")]
        row["auc_disagreement"] = np.nanmax(aucs) - np.nanmin(aucs)
        row["auc_disagreement_flag"] = bool(row["auc_disagreement"] > .05)
        rows.append(row)
    return pd.DataFrame(rows), per_repeat


def matrices(pred, frame):
    """risk / call90 / fold arrays (repeats x sessions) aligned to frame order, per model."""
    index = pd.MultiIndex.from_frame(frame[KEY])
    out = {}
    for model, part in pred.groupby("model", sort=False):
        risk, call, fold = [], [], []
        for _, rep in part.groupby("repeat"):
            rep = rep.set_index(KEY).reindex(index)
            risk.append(rep.risk.to_numpy())
            call.append(rep.call90.to_numpy(bool))
            fold.append(rep.fold.to_numpy())
        out[model] = (np.vstack(risk), np.vstack(call), np.vstack(fold))
    return out


def within_fold_rank(risk, fold):
    """Percentile rank of each score within its outer fold (removes fold offsets)."""
    ranked = np.empty_like(risk, dtype=float)
    for k in np.unique(fold):
        mask = fold == k
        # Mid-rank percentile: a fold whose scores are all tied maps to exactly 0.5.
        ranked[mask] = (rankdata(risk[mask]) - 0.5) / mask.sum()
    return ranked


def bootstrap_draws(frame, seed=BOOT_SEED, iterations=BOOT):
    rng = np.random.default_rng(seed)
    groups = list(frame.groupby("participant_id", sort=True).indices.values())
    return [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            for _ in range(iterations)]


def precision_of(y, call):
    return ratio((y & call).sum(), call.sum())


def within_game(pred, frame, cohort):
    rows = []
    mats = matrices(pred, frame)
    for game in FOCUS_GAMES:
        mask = frame.game_name.eq(game).to_numpy()
        sub = frame[mask].reset_index(drop=True)
        y = sub.label.to_numpy(bool) if "label" in sub else sub.high_risk.to_numpy(bool)
        draws = bootstrap_draws(sub)
        for model, (risk, _, fold) in mats.items():
            r = risk[:, mask]
            # Pooled within-game AUC mixes fold-specific offsets, so a score that is
            # constant within the game (e.g. game-only) need not sit at 0.5. The
            # within-fold-ranked version ranks inside each outer fold first.
            ranked = np.vstack([within_fold_rank(rr, ff) for rr, ff in zip(r, fold[:, mask])])
            result = dict(cohort=cohort, game=game, model=model, sessions=int(mask.sum()),
                          high_risk=int(y.sum()))
            for tag, scores in (("pooled", r), ("within_fold_ranked", ranked)):
                values = [np.mean([fast_auc(y[d], rr[d]) for rr in scores]) for d in draws
                          if y[d].any() and not y[d].all()]
                result.update({f"auc_{tag}": np.nanmean([fast_auc(y, rr) for rr in scores]),
                               f"auc_{tag}_ci_low": np.quantile(values, .025),
                               f"auc_{tag}_ci_high": np.quantile(values, .975)})
            result["valid_draws"] = len(values)
            rows.append(result)
    return pd.DataFrame(rows)


def paired(pred, frame, cohort, references):
    mats = matrices(pred, frame)
    y = frame.high_risk.to_numpy(bool) if "label" not in frame else frame.label.to_numpy(bool)
    draws = bootstrap_draws(frame)

    def stats(index):
        result = {}
        for model, (risk, call, _) in mats.items():
            result[model] = (np.mean([fast_ap(y[index], rr[index]) for rr in risk]),
                             np.nanmean([precision_of(y[index], cc[index]) for cc in call]))
        return result

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        point = stats(np.arange(len(frame)))
        boot = [stats(d) for d in draws]
    rows = []
    for ref in references:
        if ref not in mats:
            continue
        for model in mats:
            if model == ref:
                continue
            for j, metric in enumerate(("ap", "precision_R90")):
                diffs = np.array([b[model][j] - b[ref][j] for b in boot], float)
                diffs = diffs[~np.isnan(diffs)]
                rows.append(dict(cohort=cohort, model=model, reference=ref, metric=metric,
                                 model_value=point[model][j], reference_value=point[ref][j],
                                 difference=point[model][j] - point[ref][j],
                                 ci_low=np.quantile(diffs, .025), ci_high=np.quantile(diffs, .975),
                                 share_draws_above_zero=float((diffs > 0).mean()),
                                 valid_draws=len(diffs)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ selection
def select(board):
    """Fixed rule: among models with mean precision@R90 > game-only's, highest mean AP;
    if APs differ by < 0.02, fewer inputs wins; if none beats game-only, Game + B5."""
    ok = board[board.status.eq("ok")].set_index("model")
    game = ok.loc["Game only"]
    eligible = ok[(ok.precision_R90_mean > game.precision_R90_mean)
                  & ~ok.index.isin(["Game only", "Constant (training prevalence)"])]
    if eligible.empty:
        return dict(selected="Game + B5", beats_game_only=False,
                    reason=("No model has higher mean precision at R90 than game-only "
                            f"({game.precision_R90_mean:.3f}); by rule the final baseline is "
                            "Game + B5 and motion adds no measurable benefit beyond game identity."),
                    eligible="")
    top_ap = eligible.ap_mean.max()
    near = eligible[eligible.ap_mean >= top_ap - 0.02]
    near = near.sort_values(["n_inputs", "ap_mean"], ascending=[True, False])
    chosen = near.index[0]
    return dict(selected=chosen, beats_game_only=True, eligible="; ".join(eligible.index),
                reason=(f"{len(eligible)} model(s) beat game-only precision@R90 "
                        f"({game.precision_R90_mean:.3f}). Highest AP {top_ap:.3f} "
                        f"({eligible.ap_mean.idxmax()}). Within 0.02 of it: "
                        f"{', '.join(near.index)}; fewest inputs -> {chosen}."))


# ------------------------------------------------------------------ plotting
def pr_plot(pred, frame, selected):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/classification_mpl"))
    sys.path.append(str(ROOT / ".venv/classification_packages"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
              "#8a5a00"]
    rep = pred[pred.repeat.eq(1)]
    fig, ax = plt.subplots(figsize=(9, 6.5), dpi=150)
    others = [m for m in rep.model.unique() if m not in ("Game only",)]
    for i, model in enumerate(others):
        part = rep[rep.model.eq(model)]
        precision, recall, _ = precision_recall_curve(part.label, part.risk)
        ap = average_precision_score(part.label, part.risk)
        style = "-" if i < len(colors) else "--"
        width = 2.6 if model == selected else 1.4
        label = f"{model} (AP {ap:.2f})" + ("  <- selected" if model == selected else "")
        ax.step(recall, precision, where="post", color=colors[i % len(colors)], ls=style,
                lw=width, label=label, alpha=.95)
    part = rep[rep.model.eq("Game only")]
    precision, recall, _ = precision_recall_curve(part.label, part.risk)
    ap = average_precision_score(part.label, part.risk)
    ax.step(recall, precision, where="post", color="#191919", ls="--", lw=2.8,
            label=f"Game only - reference (AP {ap:.2f})")
    prevalence = part.label.mean()
    ax.axhline(prevalence, color="#9c9c9c", lw=1, ls=":")
    ax.text(.01, prevalence + .01, f"prevalence {prevalence:.2f}", fontsize=8, color="#666666")
    ax.axvline(.9, color="#cccccc", lw=1)
    ax.text(.905, .02, "recall 0.90", fontsize=8, color="#666666", rotation=90)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.02),
           title=f"Out-of-fold precision-recall, {len(frame)}-session cohort, Kennedy label "
                 "(repeat 1, seed 42)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#eeeeee", lw=.6)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "pr_curves.png")
    plt.close(fig)


# ------------------------------------------------------------------ main
def main(cohort="all", repeats=5, seed=42):
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = list(range(seed, seed + repeats))
    sessions, slot_cols = assemble()
    labels = label_comparison(sessions)
    print(labels.to_string(index=False))
    frames = cohort_frames(sessions, cohort)
    fold_tables = {name: make_folds(frame, name, seeds) for name, frame in frames.items()}
    folds = pd.concat(fold_tables.values(), ignore_index=True)
    folds.to_csv(OUT / "folds.csv", index=False)
    print("\nPositives per fold (Kennedy label):")
    print(folds.groupby(["cohort", "repeat", "fold"]).high_risk.agg(["sum", "size"])
          .unstack("fold").to_string())
    leak = folds.groupby(["cohort", "repeat", "participant_id"]).fold.nunique().gt(1).sum()
    assert leak == 0, "participant in more than one test fold"

    meta = {m[1]: dict(name=m[0], id=m[1], features=m[2], needs_m2=m[3], n_inputs=m[4])
            for m in MODELS}
    all_pred, boards, within, pairs = [], {}, [], []
    for name, frame in frames.items():
        available = {k: v for k, v in meta.items() if name == "111" or not v["needs_m2"]}
        runnable = [(v["name"], k, v["features"]) for k, v in available.items()
                    if v["features"] is not None]
        print(f"\nCohort {name}: {len(frame)} sessions, {int(frame.high_risk.sum())} high-risk")
        pred = run_models(frame, fold_tables[name], runnable, "high_risk", slot_cols, name)
        all_pred.append(pred)
        board, _ = leaderboard(pred, frame, available)
        boards[name] = board
        board.to_csv(OUT / f"leaderboard_{name}.csv", index=False)
        labelled = frame.assign(label=frame.high_risk)
        within.append(within_game(pred, labelled, name))
        refs = ["Game only"] + (["B5 (acceleration + M2)"] if name == "111" else [])
        pairs.append(paired(pred, labelled, name, refs))
    selection = None
    if "111" in frames:
        frame = frames["111"]
        # Second sessions only (exploratory): same outer folds restricted to session 2.
        second = frame[frame.session_number.eq(2)].reset_index(drop=True)
        second_folds = fold_tables["111"].merge(second[KEY], on=KEY)
        print(f"\nSecond sessions only: n = {len(second)}, high-risk = {int(second.high_risk.sum())}")
        pred2 = run_models(second, second_folds, [(m[0], m[1], m[2]) for m in SECOND_SESSION_MODELS],
                           "high_risk", slot_cols, "second_sessions")
        all_pred.append(pred2)
        meta2 = {m[1]: dict(name=m[0], id=m[1], features=m[2], n_inputs=m[3])
                 for m in SECOND_SESSION_MODELS}
        board2, _ = leaderboard(pred2, second, meta2, constant_id=None)
        board2.insert(0, "analysis", f"second sessions only, n = {len(second)} "
                                     f"({int(second.high_risk.sum())} high-risk); exploratory")
        board2.to_csv(OUT / "second_session.csv", index=False)
        pairs.append(paired(pred2, second.assign(label=second.high_risk), "second_sessions",
                            ["Game only", "B5 (acceleration + M2)"]))
        # Appendix: legacy label, same 111 folds.
        runnable = [(v["name"], k, v["features"]) for k, v in meta.items()
                    if v["features"] is not None]
        pred_legacy = run_models(frame, fold_tables["111"], runnable, "high_risk_legacy",
                                 slot_cols, "legacy_111")
        legacy_frame = frame.assign(high_risk=frame.high_risk_legacy)
        board_legacy, _ = leaderboard(pred_legacy, legacy_frame, meta)
        keep = ["model", "sessions", "high_risk", "status", "auc_pooled_mean", "auc_pooled_sd",
                "ap_mean", "ap_sd", "precision_R90_mean", "precision_R90_sd", "recall_R90_mean",
                "fp_R90_mean", "tp_R90_mean"]
        board_legacy.reindex(columns=keep).assign(
            label="legacy (sum of 16 items x 3.74 > 30); appendix only").to_csv(
            OUT / "appendix_legacy_label.csv", index=False)
        selection = select(boards["111"])
        selection["literature_mathematical_baseline"] = "M2 (Irmak accumulated gravity conflict)"
        pd.DataFrame([selection]).to_csv(OUT / "selection.csv", index=False)
        pred111 = pd.concat(all_pred, ignore_index=True)
        pred111 = pred111[pred111.analysis.eq("111")]
        chosen = pred111[pred111.model.eq(selection["selected"]) & pred111.repeat.eq(1)]
        chosen = chosen.set_index(KEY).reindex(pd.MultiIndex.from_frame(frame[KEY])).reset_index()
        chosen.rename(columns={"session_number": "session", "game_name": "game"})[
            ["participant_id", "session", "game", "risk", "label", "fold"]].to_csv(
            OUT / "final_baseline_risk_scores.csv", index=False)
        pr_plot(pred111, frame, selection["selected"])
    pd.concat(within, ignore_index=True).to_csv(OUT / "within_game.csv", index=False)
    pd.concat(pairs, ignore_index=True).to_csv(OUT / "paired_differences.csv", index=False)
    pd.concat(all_pred, ignore_index=True).to_csv(OUT / "oof_predictions.csv", index=False)

    # Verify the fast metrics against scikit-learn on one prediction set.
    sample = all_pred[0][all_pred[0].repeat.eq(1) & all_pred[0].model.eq("Game only")]
    assert abs(fast_ap(sample.label, sample.risk)
               - average_precision_score(sample.label, sample.risk)) < 1e-12
    assert abs(fast_auc(sample.label, sample.risk) - roc_auc_score(sample.label, sample.risk)) < 1e-12

    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        for name, board in boards.items():
            cols = ["model", "ap_mean", "ap_sd", "auc_pooled_mean", "auc_within_fold_ranked_mean",
                    "precision_R90_mean", "recall_R90_mean", "fp_R90_mean", "precision_R80_mean",
                    "recall_R80_mean", "brier_mean", "auc_disagreement_flag"]
            print(f"\nLeaderboard {name} (sorted by AP):")
            print(board.sort_values("ap_mean", ascending=False, na_position="last")[cols]
                  .to_string(index=False))
        if selection:
            print("\nSELECTED FINAL BASELINE:", selection["selected"])
            print(selection["reason"])
    print(f"\nDone in {time.time() - started:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", choices=["all", "111", "120"], default="all")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.cohort, args.repeats, args.seed)
