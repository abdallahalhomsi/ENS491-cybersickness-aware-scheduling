"""Matched first-minute SVM and USB traffic evaluation for Questset."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate_svc_baseline import ACCEL, ROOT, OUTPUT, metrics, operating
from evaluate_svc_extension import crossfit, cutoff, logistic

sys.path.insert(0, str(ROOT))
from src.features.extract_full_questset_traffic import summarize_traffic

OUT = ROOT / "results/svc_network_extension"
RAW = ROOT / "data/raw/Questset"
KEY = ["participant_id", "session_number"]
SVM = ["accumulated"]
FAMILIES = {
    "rate": ["bitrate_mbps_dl", "bitrate_mbps_ul"],
    "variability": ["dl_mbps_1s_cv", "ul_mbps_1s_cv", "dl_mbps_100ms_peak_mean"],
    "arrival": ["dl_iat_p95", "dl_iat_cv", "ul_iat_cv"],
    "size_balance": ["dl_packet_size_p95", "ul_packet_size_mean", "dl_ul_packet_ratio"],
    "frame_proxy": ["frame5_gap_p95_ms", "frame5_long_gap_fraction", "frame5_groups_per_s"],
}
MODELS = {"B2": ACCEL, "B5": ACCEL+SVM, "N1": [], "N2": ACCEL,
          "N3": SVM, "N4": ACCEL+SVM}
C_GRID = (.01, .1, 1.)


def read_minute(path, scan_to_end=False):
    chunks = []
    crossing = False
    for frame in pd.read_csv(path, usecols=["time", "size", "direction"], chunksize=100_000):
        t = frame.time.to_numpy()
        if not np.isfinite(t).all():
            raise ValueError(f"Nonfinite traffic clock in {path.name}")
        chunks.append(frame[frame.time.between(0, 60, inclusive="left")])
        crossing |= t.max() >= 60
        # Complete-cohort prefixes are cross-checked with the existing full
        # scan. For the incomplete cohort, read the full file here.
        if not scan_to_end and t.min() >= 60:
            break
    captured = pd.concat(chunks, ignore_index=True)
    order_steps = np.diff(captured.time.to_numpy())
    audit = dict(backward_timestamp_steps=int((order_steps < 0).sum()),
                 largest_backward_step_s=max(0., -order_steps.min()) if len(order_steps) else 0.)
    return captured.sort_values("time", kind="stable"), crossing, audit


def safe_cv(data):
    return float(np.std(data)/np.mean(data)) if len(data) and np.mean(data) > 0 else np.nan


def traffic_details(frame):
    result = summarize_traffic(frame, 60)
    result["dl_ul_byte_ratio"] = result["bytes_dl"] / result["bytes_ul"]
    for direction in ("dl", "ul"):
        trace = frame[frame.direction.eq(direction.upper())]
        t, sizes = trace.time.to_numpy(), trace["size"].to_numpy()
        gaps = np.diff(t)
        result.update({f"{direction}_iat_mean": gaps.mean(),
                       f"{direction}_iat_std": gaps.std(),
                       f"{direction}_iat_p95": np.quantile(gaps, .95),
                       f"{direction}_iat_cv": safe_cv(gaps),
                       f"{direction}_packet_size_mean": sizes.mean(),
                       f"{direction}_packet_size_p95": np.quantile(sizes, .95)})
        for bins, width, tag in ((60, 1., "1s"), (600, .1, "100ms")):
            rates = np.bincount(np.minimum(np.floor(t/width).astype(int), bins-1),
                                weights=sizes, minlength=bins) * 8 / (width * 1e6)
            result.update({f"{direction}_mbps_{tag}_std": rates.std(),
                           f"{direction}_mbps_{tag}_cv": safe_cv(rates),
                           f"{direction}_mbps_{tag}_peak_mean": rates.max()/rates.mean()})
        if direction == "dl":
            # Questset paper uses >5 kB; its public example uses >10 kB.
            # Group starts only. Do not fill nominal slots or infer frame loss.
            for cutoff_kb in (5, 10):
                large = t[sizes > cutoff_kb * 1000]
                starts = large[np.r_[True, np.diff(large) >= .005]] if len(large) else large
                if len(starts) < 2:
                    continue
                gap = np.diff(starts)
                result.update({f"frame{cutoff_kb}_groups_per_s": len(starts)/60,
                               f"frame{cutoff_kb}_gap_median_ms": np.median(gap)*1000,
                               f"frame{cutoff_kb}_gap_p95_ms": np.quantile(gap, .95)*1000,
                               f"frame{cutoff_kb}_long_gap_fraction": (gap >= 1.5/72).mean()})
    return result


def extract():
    eligibility = pd.read_csv(OUTPUT / "session_eligibility.csv").query("window_s == 60")
    movement = eligibility.set_index("movement_file", verify_integrity=True)
    audit, features = [], []
    for cohort, directory in (("complete", "Complete data"), ("incomplete", "Incomplete data")):
        folder = RAW / directory
        ssq_ids = set(pd.read_csv(folder / "SSQ.csv", usecols=["ID"]).ID)
        for _, meta in pd.read_csv(folder / "dataset_info.csv").iterrows():
            mov = Path(meta["Movement filepath"])
            traf = Path(meta["Traffic filepath"])
            row = movement.loc[mov.name]
            speed = meta["Game Speed"].lower()
            metadata_id = f"group{meta['Group']}_order{meta['Order']}_user{meta['User']}"
            participant = mov.parent.name
            session = 1 if (speed == "slow") == (meta["Order"] == 1) else 2
            assert participant == row.participant_id == traf.parent.name
            assert participant in ssq_ids
            assert participant.startswith(f"group{meta['Group']}_order{meta['Order']}_user")
            assert mov.name.replace("_movement.csv", "_traffic.csv") == traf.name
            assert (row.game_name, row.game_speed, row.cohort) == (meta["Game Name"], speed, cohort)
            assert pd.isna(row.session_number) or row.session_number == session
            path = folder / traf
            result = {}
            if path.exists():
                packets, crossing, clock = read_minute(path, scan_to_end=cohort == "incomplete")
                t = packets.time.to_numpy()
                occupied = np.unique(np.floor(t)).size
                valid = (np.isfinite(packets["size"]).all() and packets["size"].gt(0).all()
                         and packets.direction.isin(["UL", "DL"]).all())
                directions = packets.direction.value_counts()
                covers = (crossing and len(t) > 0 and t[0] <= .5 and occupied >= 57
                          and directions.get("UL", 0) >= 2 and directions.get("DL", 0) >= 2)
                eligible = valid and covers
                result = dict(traffic_first=t[0] if len(t) else np.nan,
                              traffic_last_pre_cutoff=t[-1] if len(t) else np.nan,
                              traffic_reaches_cutoff=crossing, occupied_1s_bins=occupied,
                              largest_interior_gap=np.diff(t).max() if len(t)>1 else np.nan,
                              duplicate_packet_times=int((np.diff(t) == 0).sum()),
                              **clock,
                              traffic_exclusion="" if eligible else
                              ("invalid_packet" if not valid else "insufficient_coverage"))
            else:
                eligible = False
                result["traffic_exclusion"] = "missing_file"
            common = dict(participant_id=participant, session_number=session, cohort=cohort,
                          metadata_id=metadata_id, metadata_id_discrepancy=metadata_id != participant,
                          game_name=row.game_name, game_speed=speed, movement_file=mov.name,
                          traffic_file=str(traf), metadata_duration=meta["Duration (Traffic)"],
                          movement_eligible=row.eligible_100ms, movement_exclusion=row.exclusion,
                          traffic_eligible=eligible, matched=eligible and row.eligible_100ms,
                          post_ssq_total=row.post_ssq_total, **result)
            audit.append(common)
            if eligible:
                features.append(common | traffic_details(packets))
    audit, features = pd.DataFrame(audit), pd.DataFrame(features)
    audit.to_csv(OUT / "session_alignment.csv", index=False)
    features.to_csv(OUT / "first_minute_traffic.csv", index=False)
    saved = pd.read_csv(ROOT / "data/processed/questset_full_traffic_features.csv")
    saved = saved[saved.window.eq("1min")]
    matching = features.merge(saved, on=KEY, suffixes=("_new", "_saved"), validate="one_to_one")
    checks = []
    for name in (
            "packet_count_total", "packet_count_dl", "packet_count_ul", "bytes_dl", "bytes_ul",
            "bitrate_mbps_dl", "bitrate_mbps_ul", "interarrival_std",
            "packet_size_p95", "dl_ul_packet_ratio"):
        delta = (matching[name+"_new"]-matching[name+"_saved"]).abs()
        checks.append(dict(feature=name, rows=len(delta), max_absolute_difference=delta.max()))
    pd.DataFrame(checks).to_csv(OUT / "processed_traffic_crosscheck.csv", index=False)
    print(f"Traffic {audit.traffic_eligible.sum()}/{len(audit)}, matched {audit.matched.sum()}.", flush=True)
    return features


def read_matched(traffic):
    traffic = traffic[traffic.matched]
    scores = pd.read_csv(OUTPUT / "session_conflict_scores.csv").query("window_s == 60")
    fields = sorted({feature for group in FAMILIES.values() for feature in group})
    data = scores.merge(traffic[KEY+["game_name", "cohort", *fields]], on=KEY,
                        validate="one_to_one", suffixes=("", "_network"))
    assert len(data) == len(traffic)
    assert data.game_name.eq(data.game_name_network).all()
    assert data.cohort.eq(data.cohort_network).all()
    assert data.target.eq(data.post_ssq_total.gt(30)).all()
    return data, fields


def fit_fold(train, test, regime, fold):
    assert not set(train.participant_id) & set(test.participant_id)
    target = train.target.to_numpy()
    predictions, selections = [], []
    for model, base in MODELS.items():
        network = model.startswith("N")
        families = FAMILIES if network else {"none": []}
        trials = []
        for family, additional in families.items():
            features = base + additional
            for c in C_GRID:
                score = crossfit(train, features, c, 4)
                tuned_threshold = cutoff(target, score)
                trials.append((family, features, c, score, tuned_threshold))
        for protocol in ("fixed", "nested"):
            candidates = []
            for family, features, c, score, threshold in trials:
                if protocol == "fixed":
                    if c != .1:
                        continue
                    positives = np.sort(score[target])[::-1]
                    threshold = positives[int(np.ceil(.90*len(positives)))-1]
                calls = operating(target, score >= threshold)
                assert calls["recall"] >= .90
                candidates.append((calls["precision"], average_precision_score(target, score),
                                   -c, family, features, threshold, calls["recall"]))
            ip, iap, neg_c, family, features, threshold, ir = max(
                candidates, key=lambda option: option[:3])
            probability = logistic(train, test, features, -neg_c)
            fields = KEY+["game_name", "cohort", "target", "post_ssq_total"]
            predictions.append(test[fields].assign(
                protocol=protocol, regime=regime, fold=fold, model=model, probability=probability,
                threshold_90=threshold, predicted=probability >= .5,
                predicted_90=probability >= threshold))
            selections.append(dict(protocol=protocol, regime=regime, fold=fold, model=model,
                                   family=family, features=",".join(features), c=-neg_c,
                                   threshold=threshold, inner_precision=ip, inner_ap=iap,
                                   inner_recall=ir, train_sessions=len(train),
                                   train_participants=train.participant_id.nunique()))
    return predictions, selections


def evaluate(data):
    from sklearn.model_selection import GroupKFold

    baseline = pd.read_csv(OUTPUT / "out_of_fold_predictions.csv", dtype={"fold": str})
    previous = baseline.query("window_s == 60 and model == 'B5' and regime == 'grouped_cv'")
    fold_map = previous.set_index(KEY).fold
    matched = data.set_index(KEY, drop=False).copy()
    if len(matched) == len(previous):
        folds = fold_map.loc[matched.index].to_numpy()
    else:
        folds = np.empty(len(matched), dtype="U2")
        for i, (_, test) in enumerate(GroupKFold(5).split(data, data.target, data.participant_id), 1):
            folds[test] = str(i)
    outer = [("grouped_cv", f, matched[folds != f], matched[folds == f])
             for f in sorted(set(folds))]
    for game in sorted(data.game_name.unique()):
        test = matched[matched.game_name.eq(game)]
        train = matched[~matched.participant_id.isin(test.participant_id)]
        assert not train.game_name.eq(game).any()
        outer.append(("held_out_game", game, train, test))
    results, selections = [], []
    for regime, fold, train, test in outer:
        batch, selected = fit_fold(train, test, regime, fold)
        results.extend(batch)
        selections.extend(selected)
        print(f"Finished {regime} {fold}", flush=True)
    result = pd.concat(results, ignore_index=True)
    if len(matched) == len(previous):
        for model in ("B2", "B5"):
            ref = baseline.query("window_s == 60 and regime == 'grouped_cv' and model == @model")
            repeat = result.query("protocol == 'fixed' and regime == 'grouped_cv' and model == @model")
            joined = repeat.merge(ref, on=KEY, validate="one_to_one", suffixes=("", "_saved"))
            np.testing.assert_allclose(joined.probability, joined.probability_saved, atol=1e-12, rtol=0)
            np.testing.assert_allclose(joined.threshold_90, joined.threshold_90_saved, atol=1e-12, rtol=0)
            assert joined.predicted_90.eq(joined.predicted_90_saved).all()
    assert result.groupby(["regime", "protocol", "model"]).size().eq(len(data)).all()
    return result, pd.DataFrame(selections)


def summaries(frame, keys):
    return pd.DataFrame([dict(zip(keys, values)) | dict(sessions=len(group),
                         high_risk=group.target.sum(), **metrics(group))
                         for values, group in frame.groupby(keys)])


def paired(frame, model, iterations=500):
    reference = frame[frame.model.eq("B5")].set_index(KEY, verify_integrity=True)
    compared = frame[frame.model.eq(model)].set_index(KEY, verify_integrity=True).loc[reference.index]
    target = reference.target.to_numpy(dtype=bool)
    assert np.array_equal(target, compared.target)
    probabilities = [f.probability.to_numpy() for f in (reference, compared)]
    calls = [f.predicted_90.to_numpy(dtype=bool) for f in (reference, compared)]
    clusters = list(reference.groupby(level="participant_id").indices.values())
    rng = np.random.default_rng(42)

    def difference(index):
        y = target[index]
        out = []
        for p, called in zip(probabilities, calls):
            result = operating(y, called[index])
            result["average_precision"] = average_precision_score(y, p[index]) if y.any() else np.nan
            result["roc_auc"] = roc_auc_score(y, p[index]) if y.any() and not y.all() else np.nan
            out.append(result)
        return {name: out[1][name]-out[0][name] for name in
                ("precision", "recall", "specificity", "f1", "fp", "tp",
                 "average_precision", "roc_auc")}

    draws = pd.DataFrame(difference(np.concatenate([clusters[i] for i in
        rng.integers(0, len(clusters), len(clusters))])) for _ in range(iterations))
    return [dict(model=model, metric=name, difference=value, ci_low=draws[name].quantile(.025),
                 ci_high=draws[name].quantile(.975), valid_draws=draws[name].count())
            for name, value in difference(np.arange(len(reference))).items()]


def diagnostics(data, fields, results):
    effects, game_stats = [], []
    for feature in fields:
        values = data[feature].dropna()
        g = data.loc[values.index].groupby("game_name")[feature]
        between = sum(len(s)*(s.mean()-values.mean())**2 for _, s in g)
        total = ((values-values.mean())**2).sum()
        effects.append(dict(feature=feature, eta_squared=between/total if total > 0 else np.nan))
        game_stats.extend(dict(feature=feature, game_name=game, n=len(s), median=s.median(),
                               p25=s.quantile(.25), p75=s.quantile(.75)) for game, s in g)
    pd.DataFrame(effects).sort_values("eta_squared", ascending=False).to_csv(
        OUT / "game_encoding.csv", index=False)
    pd.DataFrame(game_stats).to_csv(OUT / "network_by_game.csv", index=False)
    pooled = results.query("regime == 'grouped_cv'")
    features = data[KEY+fields]
    errors, transitions = [], []
    for protocol, rows in pooled.groupby("protocol"):
        base = rows[rows.model.eq("B5")].copy()
        base["b5_outcome"] = np.char.add(
            np.where(base.target.eq(base.predicted_90), "T", "F"),
            np.where(base.predicted_90, "P", "N"))
        base = base[KEY+["b5_outcome", "probability"]].rename(
            columns={"probability": "b5_probability"})
        for model, predictions in rows.groupby("model"):
            joined = predictions.merge(base, on=KEY, validate="one_to_one")
            tab = joined.groupby(["game_name", "b5_outcome"]).predicted_90.agg(["size", "sum"])
            transitions.append(tab.reset_index().rename(columns={"size": "sessions", "sum": "called"})
                               .assign(protocol=protocol, model=model))
            if model == "N4":
                errors.append(joined.merge(features, on=KEY).assign(protocol=protocol))
    pd.concat(transitions).to_csv(OUT / "b5_error_transitions.csv", index=False)
    errors = pd.concat(errors)
    errors.to_csv(OUT / "b5_error_diagnostics.csv", index=False)
    already_called = errors[errors.b5_outcome.isin(["FP", "TP"])]
    discrimination = []
    for trial in (already_called, already_called.assign(game_name="all")):
        for (protocol, game), f in trial.groupby(["protocol", "game_name"]):
            if f.target.nunique() == 2:
                discrimination.append(dict(protocol=protocol, game_name=game, sessions=len(f),
                    high_risk=int(f.target.sum()), b5_auc=roc_auc_score(f.target, f.b5_probability),
                    n4_auc=roc_auc_score(f.target, f.probability)))
    pd.DataFrame(discrimination).to_csv(OUT / "b5_positive_subset_ranking.csv", index=False)
    conditional = []
    for (protocol, game, group), f in pd.concat([
            already_called, already_called.assign(game_name="all")]).groupby(
                ["protocol", "game_name", "b5_outcome"]):
        for feature in fields:
            conditional.append(dict(protocol=protocol, game_name=game, b5_outcome=group,
                                    feature=feature,
                                    sessions=len(f), median=f[feature].median(),
                                    p25=f[feature].quantile(.25), p75=f[feature].quantile(.75)))
    pd.DataFrame(conditional).to_csv(OUT / "b5_fp_vs_tp_network.csv", index=False)


def main(reuse_traffic):
    OUT.mkdir(parents=True, exist_ok=True)
    traffic = pd.read_csv(OUT / "first_minute_traffic.csv") if reuse_traffic else extract()
    data, fields = read_matched(traffic)
    results, selections = evaluate(data)
    results.to_csv(OUT / "predictions.csv", index=False)
    selections.to_csv(OUT / "training_selections.csv", index=False)
    summaries(results, ["regime", "protocol", "model"]).to_csv(
        OUT / "model_comparison.csv", index=False)
    summaries(results, ["regime", "protocol", "game_name", "model"]).to_csv(
        OUT / "per_game.csv", index=False)
    diagnostics(data, fields, results)
    intervals = []
    for (regime, protocol), frame in results.groupby(["regime", "protocol"]):
        for model in ("B2", "N1", "N2", "N3", "N4"):
            intervals.extend(row | dict(regime=regime, protocol=protocol)
                             for row in paired(frame, model))
    pd.DataFrame(intervals).to_csv(OUT / "paired_intervals_vs_b5.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-traffic", action="store_true")
    main(parser.parse_args().reuse_traffic)
