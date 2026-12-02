"""S1/S5 audit using the frozen Kennedy v2 protocol."""
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[3] / "src/models"))
from late_fusion_baseline import load_inputs, split_grouped, FEATURES, baseline, v1, KEY

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.spatial.transform import Rotation

REF = ("game", "B5", "combined")
S1 = ("sway", "B5_sway", "combined_sway")
FEATURE_NAMES = ("horizontal_rms_m", "vertical_rms_m", "path_m_per_s", "power_01_1_share")
TARGETS = (95, 90, 85, 80, 75)
BOOT = 2000
GAMES = baseline.FOCUS_GAMES
POSE = baseline.svc.POSE


def sway_session(path):
    raw = pd.read_csv(path, usecols=POSE).query("0 <= time <= 60")
    t = raw.time.to_numpy()
    position = raw[POSE[1:4]].to_numpy()
    rotations = Rotation.from_quat(raw[POSE[4:]].to_numpy())
    dt = np.diff(t)
    assert (dt > 0).all()
    distance = np.linalg.norm(np.diff(position, axis=0), axis=1)
    linear = distance / dt
    angular = (rotations[:-1].inv()*rotations[1:]).magnitude() / dt
    good = dt <= .1
    quiet = good & (linear < np.quantile(linear[good], .25)) & (angular < np.quantile(angular[good], .25))
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False].astype(int)))
    runs = [(a,b) for a,b in zip(edges[::2],edges[1::2]) if t[b]-t[a] >= 1-1e-10]
    seconds = sum(t[b]-t[a] for a,b in runs)
    result = dict(still_seconds=seconds, still_runs=len(runs),
                  longest_still_s=max((t[b]-t[a] for a,b in runs), default=0),
                  **dict.fromkeys(FEATURE_NAMES,np.nan))
    if not runs:
        return result
    energy = np.zeros(3)
    path_length = 0.
    powers = []
    for a,b in runs:
        local = position[a:b+1]
        step = dt[a:b]
        mean = np.sum((local[:-1]+local[1:])/2*step[:,None],axis=0)/step.sum()
        centered = local-mean
        energy += np.sum((centered[:-1]**2+centered[1:]**2)/2*step[:,None],axis=0)
        path_length += distance[a:b].sum()
        if t[b]-t[a] >= 10:
            grid = t[a]+np.arange(1+int((t[b]-t[a])*50))/50
            pos = np.column_stack([np.interp(grid,t[a:b+1],p) for p in local.T])
            f, psd = welch(pos, fs=50, nperseg=500, axis=0, detrend="constant")
            spectra = psd.sum(axis=1)
            band = spectra[(f>=.1)&(f<=1)].sum()
            total = spectra[f>0].sum()
            powers.append((band*(t[b]-t[a]),total*(t[b]-t[a])))
    result.update(horizontal_rms_m=np.sqrt((energy[0]+energy[2])/seconds),
                  vertical_rms_m=np.sqrt(energy[1]/seconds),path_m_per_s=path_length/seconds)
    if powers and sum(x[1] for x in powers)>0:
        result["power_01_1_share"] = sum(x[0] for x in powers)/sum(x[1] for x in powers)
    return result


def extraction(frame):
    manifest = pd.read_csv(baseline.ROOT/"data/processed/questset_sessions_with_ssq_kennedy.csv").set_index(KEY)
    rows = []
    for entry in frame.itertuples():
        raw = manifest.loc[(entry.participant_id,entry.session_number)]
        folder = "Complete data" if raw.cohort=="complete" else "Incomplete data"
        path = baseline.RAW/folder/raw.movement_filepath
        rows.append({"participant_id":entry.participant_id,"session_number":entry.session_number,
                     "game":entry.game_name,"label":entry.label,**sway_session(path)})
    sway = pd.DataFrame(rows)
    kept = [f for f in FEATURE_NAMES if sway[f].isna().mean() <= .10]
    sway.to_csv(OUT/"sway_features.csv",index=False)
    univariate = []
    for col in FEATURE_NAMES:
        for group in ("Overall",*GAMES):
            sub = sway if group=="Overall" else sway[sway.game.eq(group)]
            valid = sub.dropna(subset=[col])
            auc = v1.fast_auc(valid.label,valid[col])
            direction = ("unavailable" if np.isnan(auc) else "higher" if auc>.5
                         else "lower" if auc<.5 else "neutral")
            univariate.append(dict(feature=col,group=group,sessions=len(sub),observed=len(valid),
                                   high_risk=int(valid.label.sum()),missing_fraction=sub[col].isna().mean(),
                                   retained=col in kept,auc_higher_risk=auc,direction=direction))
    pd.DataFrame(univariate).to_csv(OUT/"sway_univariate.csv",index=False)
    print("Sway availability:",sway[list(FEATURE_NAMES)].count().to_dict(),flush=True)
    return sway, kept


def inner_risk(train, features, seed, c):
    # v2's fold API returns only R90/R80 and the chosen C. Replay its inner
    # probabilities at that fixed C using its estimator and Platt helper.
    x = v1.design(train,features)
    y = train.label.to_numpy()
    p = np.empty(len(train))
    for fit, valid in split_grouped(train,seed):
        p[valid] = v1.logistic(c).fit(x[fit],y[fit]).predict_proba(x[valid])[:,1]
    calibrate, _ = v1.platt(p,y)
    return calibrate(p)


def predictions(frame,folds,kept):
    saved = pd.read_csv(baseline.OUT/"oof_predictions.csv",float_precision="round_trip",low_memory=False)
    saved = saved[saved.analysis.eq("111@60") & saved.model_id.isin(REF)]
    active = {r:FEATURES[r] for r in REF}
    if kept:
        active.update(dict(sway=kept,B5_sway=FEATURES["B5"]+kept,
                           combined_sway=FEATURES["combined"]+kept))
    all_ops, all_models = [], []
    index = pd.MultiIndex.from_frame(frame[KEY])
    for repeat, fold_rows in folds.groupby("repeat"):
        assignment = fold_rows.set_index(KEY).loc[index]
        np.testing.assert_array_equal(assignment.high_risk,frame.label)
        seed = int(assignment.seed.iloc[0])
        for fold in sorted(assignment.fold.unique()):
            test_mask = assignment.fold.to_numpy()==fold
            train,test = frame[~test_mask],frame[test_mask]
            assert not set(train.participant_id)&set(test.participant_id)
            test_index = pd.MultiIndex.from_frame(test[KEY])
            for name, features in active.items():
                if name in REF:
                    archive = saved[saved.repeat.eq(repeat)&saved.fold.eq(fold)&saved.model_id.eq(name)]
                    archive = archive.set_index(KEY).loc[test_index]
                    np.testing.assert_array_equal(archive.label,test.label)
                    risk = archive.risk.to_numpy()
                    c, r90, r80 = archive.iloc[0][["chosen_c","thr90","thr80"]]
                else:
                    fit = v1.fit_fold(train,test,features,seed,[])
                    risk,c,r90,r80 = (fit[k] for k in ("risk","c","thr90","thr80"))
                p = inner_risk(train,features,seed,c)
                y = train.label.to_numpy()
                thresholds = {r:v1.recall_threshold(y,p,r/100) for r in TARGETS}
                np.testing.assert_allclose([thresholds[90],thresholds[80]],[r90,r80],atol=1e-12,rtol=0)
                base = test[KEY+["game_name","label"]].assign(model=name,repeat=repeat,fold=fold,risk=risk)
                all_models.append(base.assign(call90=risk>=r90,call80=risk>=r80))
                for r in TARGETS:
                    threshold = {90:r90,80:r80}.get(r,thresholds[r])
                    all_ops.append(base.assign(target_recall=r/100,called=risk>=threshold))
    return pd.concat(all_models,ignore_index=True),pd.concat(all_ops,ignore_index=True)


def reports(frame, pred, ops, sway, kept):
    within = baseline.within_game(pred,frame,"111",BOOT)
    metrics = {}
    for name,(y,risk,fold,c90,c80) in baseline.arrays(pred,frame).items():
        metrics[name] = pd.DataFrame([baseline.metric_arrays(y,*r)
                                     for r in zip(risk,fold,c90,c80)]).mean().to_dict()
    board = pd.DataFrame.from_dict(metrics,orient="index")
    for game,tag in zip(GAMES,("cooking","forklift")):
        sub = within[within.game.eq(game)].set_index("model")
        cols = [c for c in sub if c.startswith("auc_")]
        board = board.join(sub[cols].add_suffix("_"+tag))
    names = [*REF,*S1]
    valid = [n for n in names if n in board.index]
    comparisons = [(n,r) for n in valid for r in ("combined","game") if n!=r]
    paired = baseline.paired(pred,pred,frame,comparisons,BOOT,"111","S1")
    at80 = pred.assign(call90=pred.call80)
    paired80 = baseline.paired(at80,at80,frame,comparisons,BOOT,"111","S1")
    paired80 = paired80[paired80.metric.eq("precision_R90")].assign(metric="precision_R80")
    paired = pd.concat([paired,paired80],ignore_index=True)
    for name in (item for item in S1 if item not in valid):
        for ref in ("combined","game"):
            for metric in ("ap","precision_R90","precision_R80"):
                paired.loc[len(paired),["cohort","comparison","model","reference","metric"]] = [
                    "111","S1",name,ref,metric]
    board = board.reindex(names)
    board["status"] = ["evaluated" if n in valid else "unavailable: no retained sway feature" for n in names]
    qualified = []
    for name in S1:
        p = paired[(paired.model.eq(name)) & paired.reference.eq("combined") &
                   paired.metric.isin(["precision_R90","precision_R80"])]
        passes = p.ci_low.gt(0).any() and all(board.loc[name,c]>=board.loc["combined",c] for c in
                         ("auc_within_fold_ranked_cooking","auc_within_fold_ranked_forklift"))
        if passes:
            qualified.append(name)
    best = max((n for n in S1 if n in valid),
               key=lambda n:(board.loc[n,"precision_R90"],board.loc[n,"ap"]),default=None)
    tier = max(qualified,key=lambda n:board.loc[n,"precision_R90"]) if qualified else "combined"
    board["accepted"] = board.index.isin(qualified)
    board.index.name="model"
    board.reset_index().to_csv(OUT/"leaderboard.csv",index=False)
    paired.to_csv(OUT/"paired_differences.csv",index=False)
    table=[]
    for name in (*REF,best or "best_s1_unavailable"):
        for r in TARGETS:
            d = ops[ops.model.eq(name)&ops.target_recall.eq(r/100)]
            values = pd.DataFrame([v1.confusion(g.label,g.called) for _,g in d.groupby("repeat")])
            m = {col:values[col].mean() if col in values else np.nan for col in
                 ("precision","recall","fp","fn","f1")}
            table.append(dict(model=name,target_recall=r/100,status="evaluated" if len(d) else "unavailable",**m))
    operating = pd.DataFrame(table)
    operating.to_csv(OUT/"operating_points.csv",index=False)
    coverage = sway.groupby(["game","label"]).still_seconds.agg(n="size",with_still=lambda x:x.gt(0).sum(),
                              total_seconds="sum",median_seconds="median",max_seconds="max").reset_index()
    coverage.to_csv(OUT/"still_coverage.csv",index=False)
    result_text(sway,kept,board,qualified,best,tier,operating,coverage)


def result_text(sway,kept,board,qualified,best,tier,ops,coverage):
    lines = ["# Questset sway and operating points", "",
             "The 111-session Kennedy cohort (37 high-risk), ten saved repeats and existing v2 logistic "
             "mapping, inner tuning, Platt calibration and participant-bootstrap routines were reused. "
             "SSQ label and original predictions were preserved. R90/R80 replayed the archived thresholds.", "",
             "## S1 — Still-period feasibility", "",
             "Speeds come from consecutive raw first-minute poses. Both must be strictly below their "
             "session-specific 25th percentile continuously for at least one second. Gaps over 100 ms "
             "break a run. Displacement RMS uses per-run local means with elapsed-time weighting. "
             "Path per second is 3-D distance divided by still duration. Welch uses 10-second windows "
             "of uninterrupted stillness for 0.1 Hz resolution, without padding or joining fragments.", "",
             f"**S1 verdict: {'accepted' if qualified else 'rejected'}.** "
             f"{int(sway.still_seconds.gt(0).sum())}/111 sessions have any qualifying still time. "
             f"Retained features: {', '.join(kept) if kept else 'none'}.", ""]
    for col in FEATURE_NAMES:
        lines.append(f"- {col}: {sway[col].notna().sum()}/111 observed, {sway[col].isna().mean():.1%} missing.")
    if not kept:
        lines.extend(["","All four fail the fixed 10% missingness screen. The three S1 rows are unavailable, "
                      "so the acceptance criteria cannot be met and there is no best S1 row to carry into S5. "
                      "Univariate AUC uses available cases only; values are absent when no class contrast exists."])
    else:
        lines.extend(["",f"Best S1 by R90 precision: {best}. Accepted: {', '.join(qualified) or 'none'}."])
    lines.extend(["","Quiet HMD pose is a task-context proxy. These recordings do not measure center of "
                  "pressure or confirm standardized stance. The feasibility result does not test the "
                  "postural-instability theory directly. [Riccio and Stoffregen, 1991](https://doi.org/10.1207/s15326969eco0303_2)",
                  "","| Game | High-risk label | Sessions | Sessions with stillness | Total still s | Median still s |",
                  "|---|---:|---:|---:|---:|---:|"])
    for r in coverage.itertuples():
        lines.append(f"| {r.game} | {r.label} | {r.n} | {r.with_still} | {r.total_seconds:.2f} | {r.median_seconds:.2f} |")
    lines.extend(["","## S5 — Operating points","",
                  "Thresholds use only inner training-validation predictions. Test values are repeat averages. "
                  "R90 and R80 denote recall targets, so observed test recall can differ. False positives and false negatives "
                  "are mean session counts over repeats.","",
                  "| Model | Inner recall target | Test precision | Test recall | FP | FN |",
                  "|---|---:|---:|---:|---:|---:|"])
    for r in ops[ops.status.eq("evaluated")].itertuples():
        lines.append(f"| {r.model} | {r.target_recall:.0%} | {r.precision:.1%} | {r.recall:.1%} | {r.fp:.1f} | {r.fn:.1f} |")
    lines.extend(["", "R90 is the scheduler default if retaining about 90% of high-risk sessions is the "
                  "priority; the table shows the cost of shifting that target, and no scheduler utility was measured.",
                  "", f"**Tier 1: {tier}.** R90 precision is {board.loc[tier,'precision_R90']:.1%} "
                  f"at {board.loc[tier,'recall_R90']:.1%} actual recall. R80 precision is "
                  f"{board.loc[tier,'precision_R80']:.1%} at {board.loc[tier,'recall_R80']:.1%} actual recall.",
                  "", "[Leaderboard and within-game confidence intervals](leaderboard.csv) · "
                  "[Paired comparisons](paired_differences.csv) · [Univariate AUC](sway_univariate.csv)"])
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    frame,folds = load_inputs()
    sway,kept = extraction(frame)
    frame = frame.merge(sway[KEY+kept],on=KEY,validate="one_to_one")
    pred,ops = predictions(frame,folds,kept)
    reports(frame,pred,ops,sway,kept)


if __name__=="__main__":
    main()

