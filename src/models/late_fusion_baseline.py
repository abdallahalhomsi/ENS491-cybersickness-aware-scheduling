"""Compare fixed probability averages and nested stacking on the v2 Questset cohort."""
from pathlib import Path

import final_baseline_v2 as baseline

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

v1 = baseline.v1
KEY = baseline.KEY
OUT = baseline.OUT / "late_fusion"
SOURCE_IDS = {"G": "game", "H": "human", "N": "network", "M": "B5"}
HUMAN = ["pre_ssq_total", "age", "vr_experience", "gaming_experience"]
REFERENCE_IDS = ("combined", "game")
SOURCE_SETS = ("MN", "MNH", "MNHG")
FUSION_IDS = [f"{rule}_{sources}" for rule in ("average", "stack") for sources in SOURCE_SETS]
LOGO_GAMES = (*baseline.FOCUS_GAMES, "Medal of Honor")
FEATURES = {short: features for _, short, features, *_ in baseline.MODELS
            if short in {"game", "network", "B5", "combined"}}
FEATURES["human"] = HUMAN


def load_inputs():
    folds = pd.read_csv(baseline.OUT / "folds.csv").query("cohort == 111")
    anchor = folds[folds.repeat.eq(folds.repeat.min())][KEY].reset_index(drop=True)
    labels = pd.read_csv(baseline.ROOT / "data/processed/questset_sessions_with_ssq_kennedy.csv",
                         float_precision="round_trip")
    frame = anchor.merge(labels[KEY + ["game_name", "group", "pre_ssq_total", "high_risk"]],
                         on=KEY, validate="one_to_one")
    # The saved feature cache already covers this cohort. Check before invoking
    # the baseline loader so it never falls through to extraction or writes.
    cache_file = baseline.CACHE / "session_features.pkl"
    cached_keys = pd.read_pickle(cache_file).keys()
    assert cached_keys >= set(map(tuple, frame[KEY].to_numpy()))
    cache = baseline.build_features(frame, jobs=1)
    cached_rows = [cache[k] for k in map(tuple, frame[KEY].to_numpy())]
    frame[baseline.ACCEL] = pd.DataFrame([row["acc60"] for row in cached_rows])[baseline.ACCEL]
    frame[baseline.NETWORK] = pd.DataFrame([row["net60"] for row in cached_rows])[baseline.NETWORK]
    conflict = pd.read_csv(baseline.svc.OUTPUT / "session_conflict_scores.csv")
    frame = frame.merge(conflict.loc[conflict.window_s.eq(60), KEY + baseline.M2],
                        on=KEY, validate="one_to_one")
    demographics = pd.concat(
        [pd.read_csv(baseline.RAW / folder / "Initial survey.csv")
         for _, folder in baseline.ssq_scoring.COHORTS], ignore_index=True
    ).rename(columns={"ID": "participant_id", "Age": "age",
                      "Previous VR experience (1-5)": "vr_experience",
                      "Previous general gaming experience (1-5)": "gaming_experience"})
    frame = frame.merge(demographics[["participant_id", *HUMAN[1:]]], on="participant_id",
                        how="left", validate="many_to_one")
    for column in HUMAN:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    for game, column in v1.GAMES.items():
        frame[column] = frame.game_name.eq(game).astype(float)
    frame["label"] = frame.high_risk.astype(int)
    assert len(frame) == 111 and frame.label.sum() == 37 and len(folds) == 1110
    assert not frame.duplicated(KEY).any()
    return frame, folds


def split_grouped(frame, seed):
    splitter = StratifiedGroupKFold(v1.INNER_SPLITS, shuffle=True, random_state=seed)
    for fit, valid in splitter.split(frame, frame.label, frame.participant_id):
        assert not set(frame.iloc[fit].participant_id) & set(frame.iloc[valid].participant_id)
        assert frame.iloc[fit].label.nunique() == 2
        yield fit, valid


def source_risk(train, test, source, seed):
    return v1.fit_fold(train, test, FEATURES[SOURCE_IDS[source]], seed, [])["risk"]


def crossfit_sources(frame, seed):
    scores = pd.DataFrame(index=np.arange(len(frame)), columns=list(SOURCE_IDS), dtype=float)
    for fit, valid in split_grouped(frame, seed):
        for source in SOURCE_IDS:
            scores.loc[valid, source] = source_risk(frame.iloc[fit], frame.iloc[valid], source, seed)
    assert np.isfinite(scores.to_numpy()).all()
    return scores


def stack_model(features, labels):
    # Coefficients apply directly to probabilities in [0, 1].
    return LogisticRegression(C=1, max_iter=5000).fit(features, labels)


def fusion_block(train, test, seed, archived=None, logo=False):
    inner_sources = pd.DataFrame(index=np.arange(len(train)), columns=list(SOURCE_IDS), dtype=float)
    inner_stack = {sources: np.full(len(train), np.nan) for sources in SOURCE_SETS}
    for fit, valid in split_grouped(train, seed):
        inner_fit, inner_valid = train.iloc[fit], train.iloc[valid]
        valid_sources = pd.DataFrame({s: source_risk(inner_fit, inner_valid, s, seed)
                                      for s in SOURCE_IDS})
        inner_sources.iloc[valid] = valid_sources.to_numpy()
        # Cross-fit a new source matrix inside this fit partition so the
        # validation participants cannot influence any stack training feature.
        meta_training = crossfit_sources(inner_fit, seed)
        for sources in SOURCE_SETS:
            columns = list(sources)
            model = stack_model(meta_training[columns], inner_fit.label)
            inner_stack[sources][valid] = model.predict_proba(valid_sources[columns])[:, 1]

    results, outer_sources = {}, {}
    for source, short in SOURCE_IDS.items():
        if archived is not None and short != "human":
            outer_sources[source] = archived[short].risk.to_numpy()
            continue
        # Game-only on a held-out category is exactly the training prevalence.
        features = [] if logo and source == "G" else FEATURES[short]
        result = v1.fit_fold(train, test, features, seed, [])
        outer_sources[source] = result["risk"]
        results[short] = (result["risk"], result["thr90"], result["thr80"])
    if archived is None:
        combined = v1.fit_fold(train, test, FEATURES["combined"], seed, [])
        results["combined"] = (combined["risk"], combined["thr90"], combined["thr80"])

    outer_sources = pd.DataFrame(outer_sources)
    weights = []
    for sources in SOURCE_SETS:
        columns = list(sources)
        stack = stack_model(inner_sources[columns], train.label)
        weights.extend((f"stack_{sources}", source, weight, stack.intercept_[0])
                       for source, weight in zip(columns, stack.coef_[0]))
        for method, validation, risk in (
            ("average", inner_sources[columns].mean(axis=1), outer_sources[columns].mean(axis=1)),
            ("stack", inner_stack[sources], stack.predict_proba(outer_sources[columns])[:, 1]),
        ):
            assert np.isfinite(validation).all()
            results[f"{method}_{sources}"] = (
                np.asarray(risk), *(v1.recall_threshold(train.label.to_numpy(), validation, floor)
                                    for floor in (.90, .80))
            )
    return results, weights


def outer_task(frame, seed, repeat, fold, train_mask, test_mask, saved=None, held_out=None):
    train, test = frame[train_mask], frame[test_mask]
    assert not set(train.participant_id) & set(test.participant_id)
    archived = None
    if saved is not None:
        archived = {short: rows.set_index(KEY).loc[pd.MultiIndex.from_frame(test[KEY])]
                    for short, rows in saved.groupby("model_id")}
        for rows in archived.values():
            np.testing.assert_array_equal(rows.label, test.label)
            assert rows.fold.eq(fold).all()
    results, weights = fusion_block(train, test, seed, archived, logo=held_out is not None)
    rows = []
    for short, (risk, r90, r80) in results.items():
        rows.append(test[KEY + ["game_name", "label"]].assign(
            repeat=repeat, seed=seed, fold=fold, model=short, model_id=short,
            risk=risk, call90=risk >= r90, call80=risk >= r80, thr90=r90, thr80=r80))
    if archived is not None:
        rows.extend(rows_for_model.reset_index().assign(model=short)
                    for short, rows_for_model in archived.items())
    weight_rows = [dict(repeat=repeat, fold=fold, held_out_game=held_out, model=short,
                        source=source, weight=weight, intercept=intercept)
                   for short, source, weight, intercept in weights]
    return pd.concat(rows, ignore_index=True), weight_rows


def fits(frame, folds, jobs):
    saved = pd.read_csv(baseline.OUT / "oof_predictions.csv", float_precision="round_trip")
    saved = saved[saved.analysis.eq("111@60") & saved.model_id.isin((*REFERENCE_IDS, "network", "B5"))]
    tasks, logo_tasks, splits = [], [], {}
    for repeat, assignments in folds.groupby("repeat"):
        seed = int(assignments.seed.iloc[0])
        ordered = assignments.set_index(KEY).loc[pd.MultiIndex.from_frame(frame[KEY])]
        np.testing.assert_array_equal(ordered.high_risk, frame.label)
        assert ordered.game_name.tolist() == frame.game_name.tolist()
        assert ordered.groupby(level=0).fold.nunique().eq(1).all()
        for fold in sorted(ordered.fold.unique()):
            test = ordered.fold.eq(fold).to_numpy()
            subset = saved[saved.repeat.eq(repeat) & saved.fold.eq(fold)]
            assert set(subset.model_id) == {"game", "combined", "network", "B5"}
            tasks.append(delayed(outer_task)(frame, seed, repeat, fold, ~test, test, subset))
        for number, game in enumerate(LOGO_GAMES, start=1):
            test = frame.game_name.eq(game)
            excluded = frame.participant_id.isin(frame.loc[test, "participant_id"])
            train = ~excluded
            splits[game] = dict(train_sessions=int(train.sum()), train_high_risk=int(frame.loc[train, "label"].sum()),
                                train_games=" | ".join(sorted(frame.loc[train, "game_name"].unique())),
                                test_sessions=int(test.sum()), test_high_risk=int(frame.loc[test, "label"].sum()))
            assert not frame.loc[train, "game_name"].eq(game).any()
            logo_tasks.append(delayed(outer_task)(frame, seed, repeat, number, train, test, held_out=game))
    outputs = Parallel(n_jobs=jobs, verbose=5)(tasks + logo_tasks)
    grouped = pd.concat([x[0] for x in outputs[:len(tasks)]], ignore_index=True)
    logo = pd.concat([x[0] for x in outputs[len(tasks):]], ignore_index=True)
    weights = pd.DataFrame([row for _, block in outputs for row in block])
    assert not grouped.duplicated(["model", "repeat", *KEY]).any()
    assert grouped.groupby(["model", "repeat"]).size().eq(len(frame)).all()
    assert logo.loc[logo.model.eq("game")].groupby(["repeat", "game_name"]).risk.nunique().eq(1).all()
    return grouped, logo, weights, splits


def report(frame, grouped, logo, weights, splits, iterations):
    # The v2 routines average across repeats and resample participant clusters.
    metrics = []
    for name, data in baseline.arrays(grouped, frame).items():
        y, score, fold, c90, c80 = data
        repeat_metrics = [baseline.metric_arrays(y, *r) for r in zip(score, fold, c90, c80)]
        metrics.append({"model": name, **pd.DataFrame(repeat_metrics).mean().to_dict()})
    board = pd.DataFrame(metrics).set_index("model")
    within = baseline.within_game(grouped, frame, "111", iterations)
    for game, part in within.groupby("game"):
        suffix = "cooking" if game == baseline.FOCUS_GAMES[0] else "forklift"
        cols = [c for c in part if c.startswith("auc_")]
        board = board.join(part.set_index("model")[cols].add_suffix("_" + suffix))
    comparisons = [(name, ref) for name in board.index for ref in REFERENCE_IDS if name != ref]
    paired = baseline.paired(grouped, grouped, frame, comparisons, iterations, "111", "fusion")
    logo_rows = []
    for (game, name), part in logo.groupby(["game_name", "model"]):
        auc = [v1.fast_auc(rep.label.to_numpy(bool), rep.risk.to_numpy())
               for _, rep in part.groupby("repeat")]
        logo_rows.append(dict(game=game, model=name, **splits[game], repeats=len(auc),
                              auc=np.mean(auc), auc_sd=np.std(auc, ddof=1)))
    logo_table = pd.DataFrame(logo_rows)
    combined = board.loc["combined"]
    logo_scores = logo_table.pivot(index="model", columns="game", values="auc")
    ap_low = paired.query("reference=='combined' and metric=='ap'").set_index("model").ci_low
    for name in FUSION_IDS:
        candidate = board.loc[name]
        c1 = ap_low[name] > 0 or (
            abs(candidate.ap - combined.ap) <= .02
            and all(candidate[f"auc_within_fold_ranked_{g}"] > combined[f"auc_within_fold_ranked_{g}"]
                    for g in ("cooking", "forklift"))
        )
        # Require no lower AUC in each held-out game, rather than hiding a loss in an average.
        c2 = bool((logo_scores.loc[name] >= logo_scores.loc["combined"]).all())
        board.loc[name, ["passes_ap_or_within_game", "passes_every_logo_game", "qualifies"]] = [
            str(bool(c1)), str(c2), str(bool(c1 and c2))]
    eligible = [name for name in FUSION_IDS if board.loc[name, "qualifies"] == "True"]
    winner = min(eligible, key=lambda name: ("G" in name, name.startswith("stack"),
                                            len(name.split("_")[1]), -board.loc[name, "ap"]),
                 default="combined")
    board["selected"] = board.index == winner
    weight_table = (weights.fillna({"held_out_game": "grouped_cv"})
                    .groupby(["held_out_game", "model", "source"])
                    .agg(weight_mean=("weight", "mean"), weight_sd=("weight", "std"),
                         intercept_mean=("intercept", "mean"), fits=("weight", "size")).reset_index())
    source_table = board.loc[list(SOURCE_IDS.values())].assign(source=list(SOURCE_IDS))
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, table in (
        ("late_fusion_leaderboard", board.reset_index()), ("single_source", source_table.reset_index()),
        ("logo", logo_table), ("stacking_weights", weight_table),
        ("paired_differences_fusion", paired),
    ):
        table.to_csv(OUT / f"{filename}.csv", index=False, lineterminator="\n")
    print(f"Selected baseline: {winner}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    frame, assigned = load_inputs()
    report(frame, *fits(frame, assigned, args.jobs), iterations=2000)


if __name__ == "__main__":
    main()
