"""Nested, game-blind extension analysis using the saved Questset SVM cohort."""
import argparse

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp
from scipy.special import logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_svc_baseline import (
    ACCEL, BASIS, GRAVITY, POSE, ROOT, OUTPUT, metrics, operating,
    pose_inputs, predict, simulate, thresholds,
)

OUT = ROOT / "results/svc_extension_analysis"
KEY = ["participant_id", "session_number"]
SUSCEPTIBILITY = ["pre_ssq_total", "vr_experience", "gaming_experience", "age"]
CONFLICT = ["accumulated"]
BASE = ACCEL + CONFLICT
DIRECTION = ["horizontal_conflict", "vertical_conflict"]
TEMPORAL = ["late_conflict_fraction"]
VARIABILITY = ["std_conflict", "p95_conflict"]
FAMILIES = {
    "E0_tuned": [BASE],
    "E1": [SUSCEPTIBILITY], "E2": [ACCEL + SUSCEPTIBILITY],
    "E3": [CONFLICT + SUSCEPTIBILITY], "E4": [BASE + SUSCEPTIBILITY],
    "D": [BASE + DIRECTION], "T": [BASE + TEMPORAL], "V": [BASE + VARIABILITY],
    "D+S": [BASE + DIRECTION + SUSCEPTIBILITY],
    "T+S": [BASE + TEMPORAL + SUSCEPTIBILITY],
    "V+S": [BASE + VARIABILITY + SUSCEPTIBILITY],
}
FAMILIES["Selected"] = [sets[0] for sets in FAMILIES.values()]
C_GRID = (.01, .1, 1.)
DIFFERENCES = ("precision_90", "recall_90", "average_precision", "roc_auc",
               "specificity_90", "f1_90", "fp_90", "brier")


def directional(data):
    """Replay only eligible first-minute poses through the unchanged SVM."""
    inputs, up_axes, midpoints = [], [], []
    for row in data.itertuples():
        folder = "Complete data" if row.cohort == "complete" else "Incomplete data"
        path = ROOT / "data/raw/Questset" / folder / row.participant_id / row.movement_file
        pose = pd.read_csv(path, usecols=POSE)
        pose = pose.loc[pose.time.between(0, 60), POSE].to_numpy()
        time, position, q = pose[:, 0], pose[:, 1:4], pose[:, 4:]
        assert np.diff(time).max() <= .1 and len(time) > 2
        inputs.append(pose_inputs(time, position, q, duration=60, bandwidth=6))
        grid = np.linspace(time[0], time[-1], len(inputs[-1][0]))
        # SciPy SLERP uses shortest-path interpolation on SO(3).
        native = Slerp(time, Rotation.from_quat(q))(grid)
        rotation = BASIS * native * BASIS.inv()
        up_axes.append(rotation.inv().apply(-GRAVITY / np.linalg.norm(GRAVITY)))
        midpoints.append(np.searchsorted(grid, 30.))
    force, omega, initial, steps, _ = zip(*inputs)
    steps = np.asarray(steps)
    vector, _ = simulate(np.stack(force, axis=1), np.stack(omega, axis=1),
                         np.stack(initial), steps, "sickness")
    norm = np.linalg.norm(vector, axis=2)
    total = np.trapezoid(norm, axis=0) * steps
    np.testing.assert_allclose(total, data.accumulated, atol=1e-8, rtol=0)
    np.testing.assert_allclose(norm.std(axis=0), data.std_conflict, atol=1e-8, rtol=0)
    np.testing.assert_allclose(np.quantile(norm, .95, axis=0), data.p95_conflict,
                               atol=1e-8, rtol=0)
    up = np.stack(up_axes, axis=1)
    projection = np.sum(vector * up, axis=2)
    horizontal = np.linalg.norm(vector - projection[:, :, None]*up, axis=2)
    early = []
    for j, index in enumerate(midpoints):
        fractional_step = (30. - (data.first_time.iloc[j] + (index-1)*steps[j])) / steps[j]
        last = norm[index-1, j] + fractional_step*(norm[index, j]-norm[index-1, j])
        partial = (last + norm[index-1, j])*fractional_step/2
        early.append((np.trapezoid(norm[:index, j]) + partial)*steps[j])
    result = data[KEY].assign(
        horizontal_conflict=np.trapezoid(horizontal, axis=0)*steps,
        vertical_conflict=np.trapezoid(np.abs(projection), axis=0)*steps,
        early_conflict=early, late_conflict=total-early,
        late_conflict_fraction=np.divide(total-early, total, out=np.full_like(total, .5),
                                         where=total > 0))
    assert result[DIRECTION + TEMPORAL].notna().all().all()
    result.to_csv(OUT / "directional_temporal_features.csv", index=False)
    return result


def logistic(train, test, features, c):
    assert "game_name" not in features and train.target.nunique() == 2
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=c, class_weight="balanced",
                                             max_iter=5000, random_state=42))
    return model.fit(train[features].to_numpy(), train.target.to_numpy()).predict_proba(
        test[features].to_numpy())[:, 1]


def splits(train, count):
    for fit, valid in GroupKFold(count).split(train, train.target, train.participant_id):
        assert not set(train.iloc[fit].participant_id) & set(train.iloc[valid].participant_id)
        yield fit, valid


def crossfit(train, features, c, count):
    result = np.empty(len(train))
    for fit, valid in splits(train, count):
        result[valid] = logistic(train.iloc[fit], train.iloc[valid], features, c)
    return result


def calibration_input(p):
    return logit(np.clip(p, 1e-7, 1-1e-7)).reshape(-1, 1)


def sigmoid_calibrator(train, probability):
    # Unweighted logistic recalibration on out-of-fit base predictions.
    return LogisticRegression(C=1., max_iter=5000).fit(
        calibration_input(probability), train.target)


def cutoff(target, probability):
    positive = np.sort(probability[target])[::-1]
    eligible = np.unique(positive[int(np.ceil(.90*len(positive)))-1:])
    # A threshold that adds only negatives cannot improve precision.
    def precision_at(threshold):
        called = probability >= threshold
        return np.count_nonzero(target & called) / np.count_nonzero(called)

    return max(eligible, key=lambda threshold: (precision_at(threshold), threshold))


def candidates(train, features):
    target = train.target.to_numpy()
    for c in C_GRID:
        raw, calibrated = np.empty(len(train)), np.empty(len(train))
        for fit, valid in splits(train, 4):
            tr, va = train.iloc[fit], train.iloc[valid]
            raw[valid] = logistic(tr, va, features, c)
            # The calibrator never sees the outer-inner validation labels.
            calibrator = sigmoid_calibrator(tr, crossfit(tr, features, c, 3))
            calibrated[valid] = calibrator.predict_proba(calibration_input(raw[valid]))[:, 1]
        for method, p in (("none", raw), ("sigmoid", calibrated)):
            threshold = cutoff(target, p)
            performance = operating(target, p >= threshold)
            yield dict(features=tuple(features), c=c, calibration=method,
                       threshold_90=threshold, inner_precision=performance["precision"],
                       inner_recall=performance["recall"], inner_probability=p,
                       inner_brier=np.mean((p-target)**2))


def rank(candidate):
    # Precision has priority. Use calibration error and stronger
    # regularization only to break ties.
    return (candidate["inner_precision"], -candidate["inner_brier"], -candidate["c"])


def evaluate_fold(train, test, template):
    assert not set(train.participant_id) & set(test.participant_id)
    trial = {tuple(features[0]): list(candidates(train, features[0]))
             for name, features in FAMILIES.items() if name != "Selected"}
    fitted = []
    diagnostics = []
    for family, feature_sets in FAMILIES.items():
        available = [candidate for features in feature_sets for candidate in trial[tuple(features)]]
        variants = [(family, available)]
        if family == "E0_tuned":
            variants.extend((f"E0_{method}", [c for c in available if c["calibration"] == method])
                            for method in ("none", "sigmoid"))
        for name, options in variants:
            chosen = max(options, key=rank)
            features, c = list(chosen["features"]), chosen["c"]
            probability = logistic(train, test, features, c)
            if chosen["calibration"] == "sigmoid":
                inner_raw = next(candidate["inner_probability"] for candidate in trial[tuple(features)]
                                 if candidate["c"] == c and candidate["calibration"] == "none")
                mapper = sigmoid_calibrator(train, inner_raw)
                probability = mapper.predict_proba(calibration_input(probability))[:, 1]
            threshold = chosen["threshold_90"]
            decisions = {"model": name, "probability": probability, "threshold_90": threshold,
                         "predicted": probability >= .5, "predicted_90": probability >= threshold}
            fitted.append(template.assign(**decisions))
            diagnostics.append(dict(
                model=name, regime=template.regime.iloc[0], fold=template.fold.iloc[0],
                features=",".join(features), c=c, calibration=chosen["calibration"],
                threshold_90=threshold, inner_precision=chosen["inner_precision"],
                inner_recall=chosen["inner_recall"], inner_brier=chosen["inner_brier"]))
    return fitted, diagnostics


def prediction_rows(train, test, template, name, features):
    p = predict(train, test, features)
    threshold = thresholds(train, features)
    return template.assign(model=name, probability=p, threshold_90=threshold,
                           predicted=p >= .5, predicted_90=p >= threshold)


def shared_horizons(sessions, reference):
    views = {window: sessions[sessions.window_s.eq(window)].set_index(KEY, drop=False)
             for window in (60, 180)}
    common = views[60].index.intersection(views[180].index)
    assignment = reference[reference.model.eq("B5")].set_index(KEY, drop=False).loc[common]
    predictions = []
    for window, view in views.items():
        cohort = view.loc[common]
        for fold, template in assignment.groupby("fold", sort=False):
            test = cohort.loc[template.index]
            train = cohort[~cohort.participant_id.isin(test.participant_id)]
            template = template.assign(
                accumulated=test.accumulated.to_numpy(), train_sessions=len(train),
                train_high_risk=int(train.target.sum()))
            predictions.append(prediction_rows(train, test, template,
                                                f"B5_{window}s", BASE).assign(window_s=window))
    output = pd.concat(predictions, ignore_index=True)
    return output, paired(output, "B5_60s", "B5_180s")


def paired(frame, candidate, reference, iterations=500):
    a = frame[frame.model.eq(candidate)].set_index(KEY, verify_integrity=True)
    b = frame[frame.model.eq(reference)].set_index(KEY, verify_integrity=True).loc[a.index]
    assert np.array_equal(a.target, b.target)
    clusters = list(a.groupby(level="participant_id").indices.values())
    rng = np.random.default_rng(42)

    def delta(left, right):
        m1, m2 = metrics(left), metrics(right)
        return {metric: m1[metric] - m2[metric] for metric in DIFFERENCES}

    draws = []
    for _ in range(iterations):
        indices = np.concatenate([clusters[i] for i in
                                  rng.integers(0, len(clusters), len(clusters))])
        draws.append(delta(a.iloc[indices], b.iloc[indices]))
    frame = pd.DataFrame(draws)
    return [dict(model=candidate, reference=reference, metric=key, difference=value,
                 ci_low=frame[key].quantile(.025), ci_high=frame[key].quantile(.975),
                 valid_draws=frame[key].count()) for key, value in delta(a, b).items()]


def audit_errors(data, prediction):
    diagnostic = prediction[KEY + ["probability", "threshold_90", "predicted_90"]].merge(
        data, on=KEY, validate="one_to_one")
    outcome = np.where(diagnostic.predicted_90, "P", "N")
    correct = np.where(diagnostic.target.eq(diagnostic.predicted_90), "T", "F")
    diagnostic["group"] = np.char.add(correct, outcome)
    assert diagnostic.group.value_counts().to_dict() == {"TN": 45, "FP": 39, "TP": 25, "FN": 2}
    diagnostic["boundary_distance"] = diagnostic.post_ssq_total.sub(30).abs()
    statistics = []
    for group, partition in diagnostic.groupby("group"):
        for feature in SUSCEPTIBILITY + BASE + ["post_ssq_total", "boundary_distance"]:
            values = partition[feature]
            statistics.append(dict(group=group, feature=feature, n=values.count(),
                                   missing=values.isna().sum(),
                                   median=values.median(), p25=values.quantile(.25),
                                   p75=values.quantile(.75), mean=values.mean()))
    bins = pd.cut(diagnostic.boundary_distance, [-1, 5, 10, np.inf],
                  labels=["within_5", "over_5_to_10", "over_10"])
    return {
        "error_sessions": diagnostic[KEY + ["game_name", "group", "probability",
                                  "threshold_90", *SUSCEPTIBILITY, *BASE,
                                  "post_ssq_total", "boundary_distance"]],
        "error_feature_distributions": pd.DataFrame(statistics),
        "error_by_game": pd.crosstab(diagnostic.game_name, diagnostic.group).reset_index(),
        "error_by_boundary_distance": pd.crosstab(bins, diagnostic.group).reset_index(),
    }


def summary(frame, group_columns):
    rows = []
    for keys, group in frame.groupby(group_columns):
        if not isinstance(keys, tuple):
            keys = (keys,)
        p = group.probability
        target = group.target
        # Signed calibration-in-the-large diagnostic on the probability scale.
        # The baseline uses only prevalence available in each training fold.
        prior = group.train_high_risk / group.train_sessions
        rows.append(dict(zip(group_columns, keys)) | dict(
            sessions=len(group), high_risk=target.sum(), **metrics(group),
            mean_probability=p.mean(), observed_prevalence=target.mean(),
            calibration_gap=p.mean()-target.mean(),
            training_prior_brier=np.mean((prior-target)**2)))
    return pd.DataFrame(rows)


def additional_diagnostics(scores, reference, data, results):
    """Verify calibration at fixed B5 regularization and save paired diagnostics."""
    shared, change = shared_horizons(scores, reference)
    summary(shared, ["model"]).to_csv(OUT / "shared_window_comparison.csv", index=False)
    shared.to_csv(OUT / "shared_window_predictions.csv", index=False)
    pd.DataFrame(change).to_csv(OUT / "shared_window_paired_intervals.csv", index=False)
    calibration = []
    e0 = results[results.model.eq("E0")]
    for (regime, fold), template in e0.groupby(["regime", "fold"], sort=False):
        test = data.loc[pd.MultiIndex.from_frame(template[KEY])]
        train = data[~data.participant_id.isin(test.participant_id)]
        fixed = e0.loc[e0.regime.eq(regime) & e0.fold.eq(fold)]
        assert fixed.train_sessions.eq(len(train)).all()
        settings = list(candidates(train, BASE))
        calibrated = next(c for c in settings if c["c"] == .1 and c["calibration"] == "sigmoid")
        raw = next(c for c in settings if c["c"] == .1 and c["calibration"] == "none")
        mapper = sigmoid_calibrator(train, raw["inner_probability"])
        probability = mapper.predict_proba(calibration_input(template.probability.to_numpy()))[:, 1]
        threshold = calibrated["threshold_90"]
        alternative = template.assign(
            model="E0_sigmoid_fixed", probability=probability, threshold_90=threshold,
            predicted=probability >= .5, predicted_90=probability >= threshold)
        calibration.extend([template, alternative])
    diag = pd.concat(calibration, ignore_index=True)
    overall = summary(diag, ["regime", "model"]).assign(game_name="all")
    per_game = summary(diag, ["regime", "game_name", "model"])
    pd.concat([overall, per_game], ignore_index=True).to_csv(
        OUT / "fixed_b5_calibration_diagnostics.csv", index=False)
    holdout = results[results.regime.eq("held_out_game") & results.game_name.eq(
        "Forklift Simulator")]
    pd.DataFrame([row for model in ("B2", "E4", "Selected")
                  for row in paired(holdout, model, "E0")]).to_csv(
        OUT / "held_out_forklift_paired_intervals.csv", index=False)


def main(reuse_directional=False):
    OUT.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(OUTPUT / "session_conflict_scores.csv")
    saved = pd.read_csv(OUTPUT / "out_of_fold_predictions.csv", dtype={"fold": str})
    expanded = pd.read_csv(ROOT / "data/processed/questset_expanded_features.csv")
    data = scores[scores.window_s.eq(60)].merge(
        expanded.loc[expanded.window.eq("1min"), KEY + SUSCEPTIBILITY],
        on=KEY, validate="one_to_one")
    assert len(data) == 111 and data.target.eq(data.post_ssq_total.gt(30)).all()
    derived = (pd.read_csv(OUT / "directional_temporal_features.csv")
               if reuse_directional else directional(data))
    data = data.merge(derived, on=KEY, how="left", validate="one_to_one")
    assert data[DIRECTION + TEMPORAL].notna().all().all()
    data = data.set_index(KEY, drop=False, verify_integrity=True)
    reference = saved.loc[saved.window_s.eq(60) & saved.regime.eq("grouped_cv")
                          & saved.model.isin(["B2", "B5"])].copy()
    b5 = reference[reference.model.eq("B5")]
    outcome = metrics(b5)
    assert [outcome[k] for k in ["tn_90", "fp_90", "fn_90", "tp_90"]] == [45, 39, 2, 25]
    error_outputs = audit_errors(data.reset_index(drop=True), b5)
    for filename, frame in error_outputs.items():
        frame.to_csv(OUT / f"{filename}.csv", index=False)
    print("Reproduced the first-minute conflict trace and reference confusion matrix.", flush=True)
    predictions = [reference[reference.model.eq("B2")]]
    tuning = []
    for regime in ("grouped_cv", "held_out_game"):
        heldout = regime == "held_out_game"
        if heldout:
            masks = [(game, data[data.game_name.eq(game)]) for game in sorted(data.game_name.unique())]
            template_model = b5
        else:
            masks = [(fold, data.loc[pd.MultiIndex.from_frame(rows[KEY])])
                     for fold, rows in b5.groupby("fold", sort=False)]
            template_model = b5
        for fold, test in masks:
            train = data[~data.participant_id.isin(test.participant_id)]
            if heldout:
                train = train[~train.game_name.eq(fold)]
            template = template_model.set_index(KEY, drop=False).loc[test.index].copy().assign(
                regime=regime, fold=fold, train_sessions=len(train),
                train_high_risk=int(train.target.sum()))
            actual = prediction_rows(train, test, template, "E0", BASE)
            if not heldout:
                np.testing.assert_allclose(actual.probability, template.probability, atol=1e-12, rtol=0)
                np.testing.assert_allclose(actual.threshold_90, template.threshold_90, atol=1e-12, rtol=0)
            else:
                predictions.append(prediction_rows(train, test, template, "B2", ACCEL))
            fitted, diagnosed = evaluate_fold(train, test, template)
            predictions.extend([actual, *fitted])
            tuning.extend(diagnosed)
            print(f"Finished {regime} fold {fold}.", flush=True)
    results = pd.concat(predictions, ignore_index=True)
    assert not results.duplicated(["regime", "model", *KEY]).any()
    assert results.groupby(["regime", "model"]).size().eq(111).all()
    pooled = results[results.regime.eq("grouped_cv")]
    differences = [row | {"comparison": "pooled_60s"}
                   for name in pooled.model.unique() if name != "E0"
                   for row in paired(pooled, name, "E0")]
    # Express the reference comparison as B5 minus B2.
    differences.extend(row | {"comparison": "reference_B5_vs_B2"}
                       for row in paired(pooled, "E0", "B2"))
    for filename, frame in {
        "model_comparison": summary(results, ["regime", "model"]),
        "per_game": summary(results, ["regime", "game_name", "model"]),
        "predictions": results,
        "training_selections": pd.DataFrame(tuning),
        "paired_intervals": pd.DataFrame(differences),
    }.items():
        frame.to_csv(OUT / f"{filename}.csv", index=False)
    additional_diagnostics(scores, reference, data, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-directional", action="store_true",
                        help="Reuse the saved first-minute directional and temporal summaries")
    main(parser.parse_args().reuse_directional)
