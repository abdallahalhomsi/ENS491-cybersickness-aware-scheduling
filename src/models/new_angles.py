"""Evaluate first-minute within-game feature angles on the frozen Kennedy cohort."""
from late_fusion_baseline import (baseline as v2, v1, load_inputs, KEY, FEATURES,
                                  split_grouped, LOGO_GAMES)
from types import FunctionType
import argparse
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation
from scipy.stats import mannwhitneyu, false_discovery_control, rankdata

OUT = v2.OUT / "new_angles"
REF = ("game", "B5", "combined")
RAW = FEATURES["combined"]
REL = ["rel_"+x for x in RAW]
A2 = ["angular_ratio","angular_difference","acc_sd_ratio","acc_sd_difference","m2_ratio","angular_slope"]
A3 = ["trigger_events","grip_events","button_events","hand_angular_speed","interaction_ratio"]
EPS = 1e-6


def relative(train, test, columns):
    grouped = train.groupby("game_name")[columns]
    mean = grouped.mean().reindex(test.game_name).to_numpy()
    sd = grouped.std(ddof=0).reindex(test.game_name).to_numpy()
    return np.divide(test[columns].to_numpy()-mean, sd, out=np.full_like(mean,np.nan),
                     where=np.isfinite(sd)&(sd>0))


class FoldRelativeLogistic:
    """Apply training-only game statistics at every v2 estimator fit."""
    def __init__(self, c, features, required):
        self.model = v1.logistic(c)
        self.features = features
        self.required = required
        self.rel = [k for k in features if k.startswith("rel_")]
        self.cols = [k[4:] for k in self.rel]

    def fit(self, x, y):
        self.training = self.decode(x)
        self.model.fit(self.transform(x), y)
        return self

    def decode(self, x):
        frame = pd.DataFrame(x, columns=self.required)
        for name in self.required[1:]:
            frame[name] = frame[name].astype(float)
        return frame

    def transform(self, x):
        x = self.decode(x)
        out = x[[k for k in self.features if k not in self.rel]].copy()
        out[self.rel] = relative(self.training,x,self.cols)
        return out[self.features].to_numpy(float)

    def predict_proba(self, x):
        return self.model.predict_proba(self.transform(x))


def fit(train,test,features,seed):
    if not any(k.startswith("rel_") for k in features):
        return v1.fit_fold(train,test,features,seed,[])
    required = list(dict.fromkeys(["game_name", *[k[4:] if k.startswith("rel_") else k for k in features]]))
    # The v2 search, calibration, and thresholds stay unchanged. Its design
    # adapter passes rows to a fold-local transformer inside each estimator.
    namespace = dict(v1.fit_fold.__globals__,
                     design=lambda frame,*args: frame[required].to_numpy(),
                     logistic=lambda c: FoldRelativeLogistic(c,features,required))
    return FunctionType(v1.fit_fold.__code__,namespace)(train,test,features,seed,[])


def extract(row):
    svc = v2.svc
    folder = "Complete data" if row.cohort=="complete" else "Incomplete data"
    path = v2.RAW/folder/row.movement_filepath
    triggers = ["LeftIndexTrigger","RightIndexTrigger"]
    grips = ["LeftHandTrigger","RightHandTrigger"]
    hands = [[f"{hand}TouchOrientation{axis}" for axis in "XYZW"] for hand in ("Left","Right")]
    raw = pd.read_csv(path,usecols=[*svc.POSE,*triggers,*grips,"TouchButtons",*hands[0],*hands[1]])
    raw = raw[raw.time.between(0,60)]
    t = raw.time.to_numpy()
    gif,omega,gravity,dt,acc = svc.pose_inputs(t,raw[svc.POSE[1:4]].to_numpy(),
                                               raw[svc.POSE[4:]].to_numpy(),60,6)
    conflict,_ = svc.simulate(gif[:,None,:],omega[:,None,:],gravity[None,:],np.array([dt]),"sickness")
    cumulative = cumulative_trapezoid(np.linalg.norm(conflict[:,0],axis=1),dx=dt,initial=0)
    np.testing.assert_allclose(cumulative[-1],row.accumulated,atol=1e-8,rtol=0)
    grid = np.linspace(t[0],t[-1],len(omega))
    half = grid<30
    angular = np.linalg.norm(omega,axis=1)
    acceleration = np.linalg.norm(acc,axis=1)
    a,b = angular[half].mean(),angular[~half].mean()
    c,d = acceleration[half].std(),acceleration[~half].std()
    m = np.interp(30,grid,cumulative)
    bins = pd.Series(angular).groupby(np.minimum(grid.astype(int),59)).mean()
    result = dict(angular_ratio=b/(a+EPS), angular_difference=b-a,
                  acc_sd_ratio=d/(c+EPS),acc_sd_difference=d-c,
                  m2_ratio=(cumulative[-1]-m)/(m+EPS),
                  angular_slope=np.polyfit(bins.index,bins,1)[0],
                  angular_first=a,acc_sd_first=c,m2_first=m)
    rates, counts = [], []
    good = np.diff(t)<=.1
    for cols in (triggers,grips,["TouchButtons"]):
        values = raw[cols].to_numpy()
        if not np.isfinite(values).all():
            rates.append(np.nan)
            counts.append(np.full(len(t)-1,np.nan))
            continue
        if cols==["TouchButtons"]:
            before,after = values[:-1,0].astype(np.int64),values[1:,0].astype(np.int64)
            events = np.array([int(x).bit_count() for x in after & ~before])
        else:
            events = ((values[:-1]<.5)&(values[1:]>=.5)).sum(axis=1)
        counts.append(events*good)
        rates.append((events*good).sum())
    speeds = []
    for cols in hands:
        q = raw[cols].to_numpy()
        if np.isfinite(q).all() and (np.linalg.norm(q,axis=1)>0).all():
            r = Rotation.from_quat(q)
            speeds.append(((r[:-1].inv()*r[1:]).magnitude()[good]/np.diff(t)[good]).mean())
    events = np.sum(counts,axis=0)
    first,second = events[t[1:]<30].sum(),events[t[1:]>=30].sum()
    return dict(zip(KEY,(row.participant_id,row.session_number))) | result | dict(
        trigger_events=rates[0],grip_events=rates[1],button_events=rates[2],
        hand_angular_speed=np.mean(speeds) if len(speeds)==2 else np.nan,
        interaction_ratio=second/(first+EPS),interaction_first=first)


def screen_block(frame, cols, iterations=0):
    rows = []
    for game in ("overall", *v2.FOCUS_GAMES):
        group = frame if game=="overall" else frame[frame.game_name.eq(game)]
        for feature in cols:
            sub = group.dropna(subset=[feature]).reset_index(drop=True)
            y = sub.label.to_numpy(bool)
            x = sub[feature].to_numpy()
            auc = v1.fast_auc(y,x)
            p = mannwhitneyu(x[y],x[~y],alternative="two-sided").pvalue if np.isfinite(auc) else np.nan
            low=high=np.nan
            if iterations and np.isfinite(auc):
                vals = [v1.fast_auc(y[d],x[d]) for d in v2.draws_for(sub,iterations)]
                low,high = np.nanquantile(vals,[.025,.975])
            rows.append(dict(feature=feature,game=game,n=len(sub),auc=auc,p=p,ci_low=low,ci_high=high,
                             direction="higher" if auc>.5 else "lower" if auc<.5 else
                             "neutral" if auc==.5 else "unavailable"))
    result = pd.DataFrame(rows)
    keep = result.game.ne("overall") & result.p.notna()
    result.loc[keep,"q_bh"] = false_discovery_control(result.loc[keep,"p"])
    return result


def cross_relative(frame, splits):
    out = np.full((len(frame),len(REL)),np.nan)
    for fit_ix,val_ix in splits:
        out[val_ix] = relative(frame.iloc[fit_ix],frame.iloc[val_ix],RAW)
    return frame.assign(**dict(zip(REL,out.T)))


def select_screen(screen, allowed):
    # Pass if BH q < .05 in either prespecified game. Ties prefer the smaller
    # q and then the name. No test-fold values enter model feature selection.
    good = screen[screen.q_bh.lt(.05)&screen.feature.isin(allowed)]
    return good.sort_values(["q_bh","feature"]).feature.drop_duplicates().head(8).tolist()


def a4_columns(train,seed,allowed):
    screened = cross_relative(train,split_grouped(train,seed))
    return select_screen(screen_block(screened,[*REL,*A2,*A3]),allowed)


def a4_fit(train,test,seed,allowed):
    # Each inner validation prediction uses feature selection from its own fit
    # subset, including cross-fitted relative features for the screen.
    oof = np.empty(len(train))
    for a,b in split_grouped(train,seed):
        tr,va = train.iloc[a],train.iloc[b]
        cols = a4_columns(tr,seed,allowed)
        oof[b] = fit(tr,va,RAW+cols,seed)["risk"]
    cols = a4_columns(train,seed,allowed)
    result = fit(train,test,RAW+cols,seed)
    y = train.label.to_numpy()
    result.update(thr90=v1.recall_threshold(y,oof,.9),thr80=v1.recall_threshold(y,oof,.8))
    return result,cols


def task(frame, train_mask, test_mask, repeat, fold, seed, models, saved=None, game=None,
         allowed=()):
    train,test = frame[train_mask],frame[test_mask]
    assert not set(train.participant_id)&set(test.participant_id)
    rows = []
    for name,cols in models.items():
        selected = []
        if name in REF and saved is not None:
            old = saved[saved.model_id.eq(name)].set_index(KEY).loc[pd.MultiIndex.from_frame(test[KEY])]
            np.testing.assert_array_equal(old.label,test.label)
            result = {"risk":old.risk.to_numpy(),"thr90":old.thr90.iloc[0],"thr80":old.thr80.iloc[0]}
        elif name=="A4":
            result,selected = a4_fit(train,test,seed,allowed)
        else:
            result = fit(train,test,[] if game and name=="game" else cols,seed)
        risk = result["risk"]
        rows.append(test[KEY+["game_name","label"]].assign(model=name,repeat=repeat,fold=fold,
                    risk=risk,call90=risk>=result["thr90"],call80=risk>=result["thr80"],
                    selected=" | ".join(selected),train_n=len(train)))
    return pd.concat(rows,ignore_index=True)


def within_differences(pred,frame,comparisons):
    data = v2.arrays(pred,frame)
    rows = []
    for game in v2.FOCUS_GAMES:
        mask = frame.game_name.eq(game).to_numpy()
        draws = v2.draws_for(frame[mask].reset_index(drop=True),2000)
        scores = {}
        for name,(y,risk,fold,*_) in data.items():
            targets = y[mask]
            ranks = [v1.within_fold_rank(r[mask],f[mask]) for r,f in zip(risk,fold)]
            indexes = [np.arange(mask.sum()), *draws]
            scores[name] = np.array([np.mean([v1.fast_auc(targets[d],r[d]) for r in ranks])
                                     if targets[d].any() and not targets[d].all() else np.nan
                                     for d in indexes])
        for name,ref in comparisons:
            values = scores[name]-scores[ref]
            lo,hi = np.nanquantile(values[1:],[.025,.975])
            rows.append(dict(model=name,reference=ref,metric="within_game_auc",game=game,
                             model_value=scores[name][0],reference_value=scores[ref][0],
                             difference=values[0],ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)


def report(frame,pred,logo,models,screen,missing):
    board = {}
    for name,(y,risk,fold,c90,c80) in v2.arrays(pred,frame).items():
        reps = pd.DataFrame([v2.metric_arrays(y,*r) for r in zip(risk,fold,c90,c80)])
        # v2 bootstrap averages the metric over repeats within each cluster draw.
        board[name] = dict(**reps.mean().to_dict(),ap_sd=reps.ap.std(),auc_pooled_sd=reps.auc_pooled.std())
    board = pd.DataFrame.from_dict(board,orient="index")
    indexes = v2.draws_for(frame,2000)
    boot = Parallel(n_jobs=8)(delayed(v2.boot_model)(*entry,indexes)
                             for entry in v2.arrays(pred,frame).values())
    for name,values in zip(v2.arrays(pred,frame),boot):
        for metric in ("ap","auc_pooled"):
            board.loc[name,[metric+"_ci_low",metric+"_ci_high"]] = values[metric].quantile([.025,.975]).to_numpy()
    within = v2.within_game(pred,frame,"111",2000)
    comparisons = [(n,r) for n in models for r in ("combined","game") if n!=r]
    pair = v2.paired(pred,pred,frame,comparisons,2000,"111","angles")
    at80 = pred.assign(call90=pred.call80)
    pair80 = v2.paired(at80,at80,frame,comparisons,2000,"111","angles")
    diff = pd.concat([pair,pair80[pair80.metric.eq("precision_R90")].assign(metric="precision_R80"),
                      within_differences(pred,frame,comparisons)],ignore_index=True)
    logo_rows = []
    for (game,name),group in logo.groupby(["game_name","model"]):
        auc = [v1.fast_auc(r.label,r.risk) for _,r in group.groupby("repeat")]
        logo_rows.append(dict(game=game,model=name,auc=np.mean(auc),auc_sd=np.std(auc,ddof=1),
                              train_n=group.train_n.iloc[0],test_n=len(group)//len(auc)))
    logo_table = pd.DataFrame(logo_rows)
    l = logo_table.pivot(index="model",columns="game",values="auc")
    accepted = []
    for name in models:
        if name in REF:
            continue
        d = diff[diff.model.eq(name)&diff.reference.eq("combined")]
        w = d[d.metric.eq("within_game_auc")]
        c1 = len(w)==2 and w.difference.gt(0).all() and w.ci_low.gt(0).any()
        c2 = d[d.metric.isin(["ap","precision_R90"])].ci_low.gt(0).any()
        c3 = l.loc[name].ge(l.loc["combined"]).all()
        board.loc[name,["within_gate","overall_gate","logo_gate"]] = [str(c1),str(c2),str(c3)]
        if c1 and c2 and c3:
            accepted.append(name)
    def feature_count(name):
        return len(models[name]) if name!="A4" else len(RAW)+max(
            (len(s.split(" | ")) if s else 0 for s in pred.loc[pred.model.eq(name),"selected"]),default=0)
    winner = min(accepted,key=lambda n:(feature_count(n),-board.loc[n,"ap"],n),default="combined")
    board["features"] = [feature_count(n) for n in board.index]
    board["selected"] = board.index==winner
    board["status"] = "evaluated"
    if "A4" not in models:
        board.loc["A4","status"] = "no BH-screened feature"
        within = pd.concat([within,pd.DataFrame([dict(game=g,model="A4",status="not fitted") for g in v2.FOCUS_GAMES])])
        logo_table = pd.concat([logo_table,pd.DataFrame([dict(game=g,model="A4",status="not fitted") for g in LOGO_GAMES])])
    for name,table in (("leaderboard",board.rename_axis("model").reset_index()),
                       ("within_game",within),("logo",logo_table),("paired_differences",diff)):
        table.to_csv(OUT/f"{name}.csv",index=False)
    write_findings(board,within,logo_table,diff,screen,missing,winner)


def write_findings(board,within,logo,diff,screen,missing,winner):
    lines=["# Within-game feature angles","",
          f"**Decision: {winner}.** The acceptance gate requires improvement in both within-game AUCs, "
          "one positive paired interval there, a positive paired AP or R90-precision interval, "
          "and no AUC loss on any of the three held-out games.","",
          "The v2 Kennedy cohort, 50 saved outer folds, v2 search/calibration/threshold routines and 2,000 participant draws were used. "
          "Reference probabilities were reused for grouped evaluation. Held-out games excluded every test participant from training. "
          "Game-only predicts training prevalence on unseen games. A1 standardization uses training-only population SD; "
          "zero or missing SD and unseen games yield missing values for the v2 imputer. A1 screen values are held-out transforms from repeat 1.","",
          "A2 uses the existing 6 Hz reconstruction and continuous M2 observer, splitting the dose integral at 30 seconds without resetting its state. "
          "Acceleration SD is SD of acceleration magnitude. Angular slope uses 1-second means. A3 counts upward crossings at 0.5 "
          "for each analog trigger and grip and newly set bits for button presses. A3 sums events across hands and averages both hands' angular speed. "
          "No events are inferred through gaps above 100 ms. Counts are per recorded first-minute window. Ratios use epsilon 1e-6. "
          "Zero-count denominators can make interaction ratios very large.","",
          "| Row | AP | R90 precision / recall | R80 precision / recall | Cooking AUC | Forklift AUC | Decision gates passed (within / overall / transfer) |",
          "|---|---:|---:|---:|---:|---:|---|"]
    for n,b in board.iterrows():
        if b.status!="evaluated":
            lines.append(f"| {n} | — | — | — | — | — | {b.status} |")
            continue
        w=within[within.model.eq(n)].set_index("game").auc_within_fold_ranked
        gates=" / ".join(str(b.get(k,"—")) for k in ("within_gate","overall_gate","logo_gate")) if n not in REF else "reference"
        lines.append(f"| {n} | {b.ap:.3f} | {b.precision_R90:.1%} / {b.recall_R90:.1%} | "
                     f"{b.precision_R80:.1%} / {b.recall_R80:.1%} | {w.iloc[0]:.3f} | {w.iloc[1]:.3f} | {gates} |")
    lines.extend(["","## Univariate screen","",
                  "AUC is scored in the higher-value direction. Within-game Mann–Whitney tests are two-sided; each participant "
                  "contributes at most one visit within a game. BH is joint across both games and all tested features. "
                  "Intervals resample participants holding extracted features fixed. A4 requires q < .05 in at least one game, "
                  "limits to eight columns, and repeats screening on training data only for prediction.",""])
    hits=screen[screen.q_bh.lt(.05)]
    if hits.empty:
        lines.append("No individual feature survived correction. This screen provides no clear evidence of individual-feature separation within games.")
    for hit in hits.itertuples():
        lines.append(f"- {hit.feature} in {hit.game}: AUC {hit.auc:.3f}, q={hit.q_bh:.3g}, {hit.direction} values associated with risk.")
    chosen=board.loc[winner]
    lines.extend(["",f"**Recommended baseline:** {winner}, with {chosen.precision_R90:.1%} precision at "
                  f"{chosen.recall_R90:.1%} actual R90 recall and {chosen.precision_R80:.1%} precision at "
                  f"{chosen.recall_R80:.1%} actual R80 recall.","",
                  "A3 missingness by game is in [a3_missingness.csv](a3_missingness.csv). Near-zero denominators are "
                  "listed in [denominator_audit.csv](denominator_audit.csv)."])
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=8)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    frame,folds=load_inputs()
    manifest=pd.read_csv(v2.ROOT/"data/processed/questset_sessions_with_ssq_kennedy.csv")
    raw=frame[KEY+["accumulated"]].merge(manifest[KEY+["cohort","movement_filepath"]],on=KEY,validate="one_to_one")
    derived=pd.DataFrame(Parallel(n_jobs=args.jobs,verbose=5)(delayed(extract)(r) for r in raw.itertuples(index=False)))
    frame=frame.merge(derived,on=KEY,validate="one_to_one")
    missing=frame.groupby("game_name")[A3].agg(lambda col:col.isna().mean())
    missing.to_csv(OUT/"a3_missingness.csv")
    retained=[k for k in A3 if frame[k].isna().mean()<=.10]
    denominators=["angular_first","acc_sd_first","m2_first","interaction_first"]
    pd.DataFrame([dict(denominator=k,n_finite=frame[k].count(),near_zero=frame[k].abs().le(EPS).sum())
                  for k in denominators]).to_csv(OUT/"denominator_audit.csv",index=False)
    first=folds[folds.repeat.eq(1)].set_index(KEY).loc[pd.MultiIndex.from_frame(frame[KEY])].fold.to_numpy()
    screen_frame=cross_relative(frame,[(np.flatnonzero(first!=f),np.flatnonzero(first==f)) for f in sorted(set(first))])
    for tag,cols in (("A1",REL),("A2",A2+denominators[:3]),("A3",A3+denominators[3:])):
        screen_frame[KEY+["game_name","label",*cols]].to_csv(OUT/f"features_{tag}.csv",index=False)
    screen=screen_block(screen_frame,[*REL,*A2,*A3],2000)
    screen.to_csv(OUT/"univariate_screen.csv",index=False)
    allowed=[*REL,*A2,*retained]
    models={k:FEATURES[k] for k in REF} | {
        "A1a":REL[:len(FEATURES["B5"])], "A1b":REL, "A1c":FEATURES["game"]+REL,
        "A2":A2,"B5+A2":FEATURES["B5"]+A2,"Combined+A2":RAW+A2}
    if retained:
        models.update({"A3":retained,"Combined+A3":RAW+retained})
    if select_screen(screen,allowed):
        models["A4"]=RAW
    print("Screen complete; A4:", "A4" in models,flush=True)
    saved=pd.read_csv(v2.OUT/"oof_predictions.csv",float_precision="round_trip",low_memory=False)
    saved=saved[saved.analysis.eq("111@60")&saved.model_id.isin(REF)]
    tasks,logo=[],[]
    for repeat,assign in folds.groupby("repeat"):
        seed=int(assign.seed.iloc[0])
        aligned=assign.set_index(KEY).loc[pd.MultiIndex.from_frame(frame[KEY])]
        np.testing.assert_array_equal(aligned.high_risk,frame.label)
        for f in sorted(aligned.fold.unique()):
            test=aligned.fold.eq(f).to_numpy()
            old=saved[saved.repeat.eq(repeat)&saved.fold.eq(f)]
            tasks.append(delayed(task)(frame,~test,test,repeat,f,seed,models,saved=old,allowed=allowed))
        for game in LOGO_GAMES:
            test=frame.game_name.eq(game)
            train=~frame.participant_id.isin(frame.loc[test,"participant_id"])
            logo.append(delayed(task)(frame,train,test,repeat,0,seed,models,game=game,allowed=allowed))
    fits=Parallel(n_jobs=args.jobs,verbose=5)(tasks+logo)
    report(frame,pd.concat(fits[:len(tasks)]),pd.concat(fits[len(tasks):]),models,screen,missing)


if __name__=="__main__":
    main()

