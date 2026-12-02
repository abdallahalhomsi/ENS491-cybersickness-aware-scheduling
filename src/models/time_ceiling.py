"""Retrospective window comparison using the frozen Kennedy v2 protocol."""
from late_fusion_baseline import baseline as v2, v1, load_inputs, KEY
from scipy.spatial.transform import Rotation
from src.features.build_second_generation_features import calculate_motion_signals
from html import escape
from joblib import Parallel, delayed
import argparse
import numpy as np
import pandas as pd

OUT = v2.OUT/"time_ceiling"
WINDOWS = ("60","120","180","300","full")
ACCEL = v2.ACCEL
NETWORK = v2.NETWORK
PEAK = "dl_mbps_100ms_peak_mean"
MODELS = {"B5":ACCEL+["m2_rate"],"Combined LR":ACCEL+["m2_rate"]+NETWORK}
BOOT = 2000


def pose_segments(pose):
    raw = pose[v2.svc.POSE].to_numpy()
    valid = np.isfinite(raw).all(axis=1)&(np.linalg.norm(raw[:,4:],axis=1)>0)
    invalid_edge = ~valid[:-1] | ~valid[1:]
    dt = np.diff(raw[:,0])
    q = Rotation.from_quat(np.where(valid[:,None],raw[:,4:],[0,0,0,1]))
    cuts = np.flatnonzero(invalid_edge|(dt<=0)|(dt>.1)|
                           (np.linalg.norm(np.diff(raw[:,1:4],axis=0),axis=1)>.10)|
                           ((q[:-1].inv()*q[1:]).magnitude()>np.deg2rad(30)))+1
    return [g for g in np.split(raw,cuts) if len(g)>=3 and g[-1,0]-g[0,0]>=.1]


def acceleration(segments):
    parts = []
    for s in segments:
        frame = pd.DataFrame(s,columns=v2.svc.POSE)
        values = calculate_motion_signals(v2.resample_movement(frame))["acceleration"]
        parts.append(values[np.isfinite(values)])
    a = np.concatenate(parts)
    return dict(zip(ACCEL,(a.mean(),a.std(),np.quantile(a,.95))))


def network_values(packets, seconds):
    details = v2.traffic_details_window(packets,seconds)
    dl = packets[packets.direction.eq("DL")]
    i = np.floor(dl.time.to_numpy()*10).astype(int)
    bins = np.bincount(i,weights=dl["size"],minlength=seconds*10)
    blocks = bins[:seconds//60*600].reshape(-1,600)
    active = blocks.mean(axis=1)>0
    details[PEAK] = (blocks[active].max(axis=1)/blocks[active].mean(axis=1)).mean()
    return {k:details.get(k,np.nan) for k in NETWORK}


def session(row,cached,cached_m2,metadata):
    folder = "Complete data" if row["cohort"]=="complete" else "Incomplete data"
    root = v2.RAW/folder
    pose = pd.read_csv(root/row["movement_filepath"],usecols=v2.svc.POSE)
    traffic = v2.read_traffic(root/row["traffic_filepath"],float("inf"),scan_to_end=True)
    key = tuple(row[k] for k in KEY)
    common_end = min(float(pose.time.max()),float(traffic.time.max()))
    # Metadata is audit-only, so show any large disagreement without using it.
    rows, inputs = [], []
    for window in WINDOWS:
        end = int(common_end) if window=="full" else int(window)
        record = dict(zip(KEY,key))|dict(window=window,observation_s=end,common_end_s=common_end,
            lasts_300=common_end>=300,label=row["label"],game_name=row["game_name"],
            metadata_common_s=metadata,eligible=False,reason="")
        if common_end<end or end<60:
            record["reason"]="short recording"
            rows.append(record)
            continue
        part = pose[pose.time.between(0,end)]
        segments = pose_segments(part)
        supported = sum(s[-1,0]-s[0,0] for s in segments)
        record["pose_supported_fraction"] = supported/end
        record["pose_segments"] = len(segments)
        if supported < .95*end:
            record["reason"]="less than 95% supported pose time"
            rows.append(record)
            continue
        if window in ("60","180") and len(segments)==1:
            acc = cached[f"acc{window}"]
        else:
            acc = acceleration(segments)
        net = cached["net60"] if window=="60" else network_values(traffic[traffic.time<end],end)
        record.update(acc|net)
        record["eligible"]=True
        if window!="full" and (int(window),*key) in cached_m2 and len(segments)==1:
            record["m2_rate"]=cached_m2[int(window),*key]/supported
        else:
            record["m2_rate"]=np.nan
            for s in segments:
                span = s[-1,0]-s[0,0]
                nominal = end if len(segments)==1 and window!="full" else span
                f,w,g,dt,_ = v2.svc.pose_inputs(s[:,0],s[:,1:4],s[:,4:],nominal,6)
                inputs.append((len(rows),f,w,g,dt))
        rows.append(record)
    return rows,inputs


def simulate_bucket(batch):
    count = max(len(x[2]) for x in batch)
    def stack(col):
        return np.stack([np.pad(x[col],((0,count-len(x[col])),(0,0)),mode="edge")
                         for x in batch],axis=1)
    dt = np.array([x[5] for x in batch])
    result,_ = v2.svc.simulate(stack(2),stack(3),np.stack([x[4] for x in batch]),dt,"sickness")
    return [(x[0],x[1],np.trapezoid(np.linalg.norm(result[:len(x[2]),i],axis=1))*x[5],
             (len(x[2])-1)*x[5]) for i,x in enumerate(batch)]


def feature_data(frame,jobs):
    cache_path=OUT/"window_features.csv"
    if cache_path.exists():
        cached=pd.read_csv(cache_path,dtype={"window":str},float_precision="round_trip")
        assert len(cached)==len(frame)*len(WINDOWS)
        np.testing.assert_array_equal(cached[cached.window.eq("60")].label,frame.label)
        assert cached[cached.window.eq("60")][KEY].reset_index(drop=True).equals(frame[KEY].reset_index(drop=True))
        return cached
    label=pd.read_csv(v2.ROOT/"data/processed/questset_sessions_with_ssq_kennedy.csv")
    manifest=frame[KEY+["label","game_name"]].merge(label[KEY+["cohort","movement_filepath","traffic_filepath"]],
                                                 on=KEY,validate="one_to_one")
    old=pd.read_csv(v2.svc.OUTPUT/"session_conflict_scores.csv").set_index(["window_s",*KEY]).accumulated.to_dict()
    cached=v2.build_features(frame,1)
    meta=[]
    for folder in ("Complete data","Incomplete data"):
        source=pd.read_csv(v2.RAW/folder/"dataset_info.csv")
        meta.extend(zip(source["Traffic filepath"].str.replace("\\","/",regex=False),
                        source[["Duration (Movement)","Duration (Traffic)"]].min(axis=1)))
    meta=dict(meta)
    tasks=Parallel(n_jobs=min(jobs,4),verbose=5,return_as="generator")(
        delayed(session)(r,cached[tuple(r[k] for k in KEY)],old,
                         meta.get(r["traffic_filepath"].replace("\\","/"),np.nan))
        for r in manifest.to_dict("records"))
    rows, inputs=[],[]
    for position,(records,packed) in enumerate(tasks):
        rows.extend(records)
        inputs.extend((position,i,*rest) for i,*rest in packed)
    print(f"Feature extraction complete. Solving {len(inputs)} new pose segments.",flush=True)
    inputs.sort(key=lambda x:len(x[2]))
    batches=[inputs[i:i+12] for i in range(0,len(inputs),12)]
    sums={}
    for batch in Parallel(n_jobs=jobs,verbose=5,return_as="generator")(
            delayed(simulate_bucket)(b) for b in batches):
        for p,i,dose,seconds in batch:
            a,b=sums.get((p,i),(0.,0.))
            sums[p,i]=(a+dose,b+seconds)
    for (p,i),(dose,seconds) in sums.items():
        rows[p*len(WINDOWS)+i]["m2_rate"]=dose/seconds
    result=pd.DataFrame(rows)
    assert result[result.window.eq("60")].eligible.all()
    assert result[result.eligible].m2_rate.notna().all()
    result.to_csv(cache_path,index=False)
    return pd.read_csv(cache_path,dtype={"window":str},float_precision="round_trip")


def run_repeat(group,assign,repeat,seed):
    ordered=assign.set_index(KEY).loc[pd.MultiIndex.from_frame(group[KEY])]
    np.testing.assert_array_equal(ordered.high_risk,group.label)
    group = group.assign(group=group.participant_id.str.extract(r"^group(\d+)_")[0].astype(int))
    return v2.run_task("time ceiling",group,[],assign,
        (group.model_name.iloc[0],group.model_name.iloc[0],MODELS[group.model_name.iloc[0]]),"label",{})


def experiment(features,folds,jobs):
    reference=features[features.window.eq("60")]
    long=reference[reference.lasts_300]
    common_keys=set(map(tuple,long[KEY].to_numpy()))
    for window in WINDOWS:
        common_keys &= set(map(tuple,features.loc[features.window.eq(window)&features.eligible,KEY].to_numpy()))
    tasks, tags, frames=[],[],{}
    for window in WINDOWS:
        avail=features[features.window.eq(window)&features.eligible].reset_index(drop=True)
        # Each comparison gets its own matched 60 s fit; the shared analysis
        # additionally uses the same supported >=300 s sessions throughout.
        for cohort,group in (("available",avail),("lasts_300",avail[avail.lasts_300]),
                             ("common_300",avail[[tuple(k) in common_keys for k in avail[KEY].to_numpy()]])):
            keys=pd.MultiIndex.from_frame(group[KEY])
            matched=reference.set_index(KEY).loc[keys].reset_index()
            for variant,data in (("observed",group),("matched_60",matched)):
                tag=(window,cohort,variant)
                frames[tag]=data
                for repeat,assignment in folds.groupby("repeat"):
                    sub=assignment.set_index(KEY).loc[keys].reset_index()
                    for model in MODELS:
                        tasks.append(delayed(run_repeat)(data.assign(model_name=model),sub,repeat,int(sub.seed.iloc[0])))
                        tags.append(tag)
    # Identical cohort/window tasks are reused, including the common 60 s fits.
    unique, mapping={},[]
    selected=[]
    for i,(tag,job) in enumerate(zip(tags,tasks)):
        window,cohort,variant=tag
        key=("60" if variant=="matched_60" else window,tuple(map(tuple,frames[tag][KEY].to_numpy())),i%20)
        if key not in unique:
            unique[key]=len(selected)
            selected.append(job)
        mapping.append(unique[key])
    completed=Parallel(n_jobs=jobs,verbose=5)(selected)
    pieces={}
    for tag,i in zip(tags,mapping):
        pieces.setdefault(tag,[]).append(completed[i])
    return {k:pd.concat(v,ignore_index=True) for k,v in pieces.items()},frames


def bootstrap(tag,pred,ref,frame):
    draws=v2.draws_for(frame,BOOT)
    da,db=v2.arrays(pred,frame),v2.arrays(ref,frame)
    rows,paired=[],[]
    for model in MODELS:
        y,risk,fold,c90,c80=da[model]
        _,base,bf,b90,b80=db[model]
        def statistic(index,estimate,ranked,ma,mb):
            return np.array([[
                v1.fast_ap(y[index],r[index]),v1.fast_auc(y[index],r[index]),
                v1.precision_of(y[index],ca[index]),v1.precision_of(y[index],cb[index]),
                *[v1.fast_auc(y[d],z[d]) for d in (
                    index[frame.game_name.to_numpy()[index]==g] for g in v2.FOCUS_GAMES)]
                ] for r,z,ca,cb in zip(estimate,ranked,ma,mb)])
        def ranks(r,f):
            z=r.copy()
            for g in v2.FOCUS_GAMES:
                yes=frame.game_name.eq(g).to_numpy()
                for i in range(len(r)):
                    z[i,yes]=v1.within_fold_rank(r[i,yes],f[i,yes])
            return z
        ar,br=ranks(risk,fold),ranks(base,bf)
        idx=np.arange(len(y))
        point=statistic(idx,risk,ar,c90,c80)
        before=statistic(idx,base,br,b90,b80)
        def drawn(p,r,a,b):
            return np.array([np.nanmean(statistic(d,p,r,a,b),axis=0) for d in draws])
        sampled=drawn(risk,ar,c90,c80)
        identical=np.array_equal(risk,base) and np.array_equal(c90,b90) and np.array_equal(c80,b80)
        delta=sampled-sampled if identical else sampled-drawn(base,br,b90,b80)
        meta=dict(window=tag[0],cohort=tag[1],model=model,n=len(y),positives=int(y.sum()))
        for i,m in enumerate(("ap","auc","precision_R90","precision_R80","cooking_auc","forklift_auc")):
            low,high=np.nanquantile(sampled[:,i],[.025,.975])
            rows.append(meta|dict(metric=m,mean=point[:,i].mean(),sd=point[:,i].std(ddof=1),ci_low=low,ci_high=high))
            low,high=np.nanquantile(delta[:,i],[.025,.975])
            paired.append(meta|dict(metric=m,baseline_60_mean=before[:,i].mean(),
                                    difference=(point[:,i]-before[:,i]).mean(),ci_low=low,ci_high=high))
        for target,calls in (("R90",c90),("R80",c80)):
            actual=[v1.confusion(y,c) for c in calls]
            for metric in ("recall","fp","fn"):
                values=np.array([r[metric] for r in actual])
                rows.append(meta|dict(metric=metric+"_"+target,mean=values.mean(),sd=values.std(ddof=1)))
    return rows,paired


def plot(metrics):
    rows=metrics[metrics.cohort.eq("common_300")]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="360">',
         '<rect width="1020" height="360" fill="white"/>',
         '<text x="15" y="24" font-size="16">Common ≥300 s cohort · Combined LR (teal), B5 (blue) · 95% participant-bootstrap intervals</text>']
    for i,(metric,title) in enumerate((("ap","Average precision"),("cooking_auc","Cooking AUC"),("forklift_auc","Forklift AUC"))):
        left=55+335*i
        svg.append(f'<text x="{left}" y="56" font-size="15">{escape(title)}</text>')
        for t in (0,.25,.5,.75,1):
            y=285-210*t
            svg.extend([f'<path d="M{left} {y}h245" stroke="#ddd"/>',
                        f'<text x="{left-8}" y="{y+3}" text-anchor="end" font-size="11">{t:g}</text>'])
        for j,w in enumerate(WINDOWS):
            x=left+60*j
            svg.append(f'<text x="{x}" y="308" text-anchor="middle" font-size="11">{w}</text>')
        for model,color,offset in (("Combined LR","#087d76",-3),("B5","#294d9c",3)):
            table=rows[(rows.model.eq(model))&rows.metric.eq(metric)].set_index("window").loc[list(WINDOWS)]
            points=[]
            for j,r in enumerate(table.itertuples()):
                x=left+60*j+offset
                y=285-210*r.mean
                y0,y1=285-210*r.ci_low,285-210*r.ci_high
                points.append(f"{x},{y:.2f}")
                svg.extend([f'<path d="M{x} {y0:.2f}V{y1:.2f}" stroke="{color}"/>',
                            f'<circle cx="{x}" cy="{y:.2f}" r="3" fill="{color}"/>'])
            svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}"/>')
    svg.append('<text x="510" y="338" text-anchor="middle" font-size="13">Window (seconds, or full common recording)</text></svg>')
    (OUT/"window_performance.svg").write_text("\n".join(svg),encoding="utf-8")


def findings(features,counts,metrics,diffs):
    lines=["# Time-window diagnostic","",
           "Kennedy labels, saved participant folds, v2 logistic search, Platt mapping, R90/R80, and 2,000 participant-cluster draws were preserved. "
           "Each matched contrast refits both windows on the exact same participants and sessions. The available cohort includes every eligible session per window. "
           "The ≥300 s analysis imposes the length requirement before each window-specific quality screen. The common ≥300 s analysis additionally "
           "holds all session IDs fixed across every window.","",
           "Full means the last complete second shared by movement and USB capture. Pose gaps above 100 ms, jumps above 10 cm or 30°, "
           "and invalid points break the observer trace; independently initialized valid segments are pooled and at least 95% of time must be supported. "
           "M2 dose is divided by supported time. Existing exact contiguous cached doses are reused where available. v2 acceleration means, SDs and percentiles "
           "are computed on supported movement segments. Network ratios, rates and distribution statistics use the selected observation interval. "
           "The downlink peak-to-mean ratio averages complete 60-second blocks, so its maximum is never searched over a longer interval. "
           "Duration is used only for eligibility, normalization and auditing.","",
           "| Cohort | Window | Sessions | High-risk | High-risk lost vs that cohort at 60 s |",
           "|---|---|---:|---:|---:|"]
    for r in counts.itertuples():
        lines.append(f"| {r.cohort} | {r.window} | {r.n} | {r.positives} | {r.high_risk_lost_vs_60} |")
    lines.extend(["","## Comparing full session with the first minute",""])
    tests=diffs[diffs.window.eq("full")&diffs.metric.isin(["ap","auc"])]
    for r in tests.itertuples():
        lines.append(f"- {r.cohort}, {r.model}, {r.metric.upper()}: {r.difference:+.3f} "
                     f"(95% CI {r.ci_low:+.3f} to {r.ci_high:+.3f}).")
    common=tests[tests.cohort.eq("common_300")]
    improved=common[common.ci_low.gt(0)]
    lines.extend(["",("**There is evidence in these summaries that full-session features provide more retrospective separation.** "
                       "Earlier fixed windows show whether the gain is already visible during gameplay. A rolling update is worth a "
                       "prospective cutoff test if gains occur before symptoms or stopping behavior dominate."
                       if len(improved) else
                       "**No clear full-session gain under the paired rule on the common ≥300 s cohort.** "
                       "This experiment does not establish that motion contains no other information or that precision has a universal ceiling. "
                       "It tests these aggregate features and this logistic readout."),"",
                  "Review B5 for a motion-only conclusion. A Combined LR gain alone cannot identify the modality responsible. "
                  "A full-session gain can reflect motion or traffic after symptom onset or near termination. "
                  "Normalizing rates cannot remove informative stopping or prove that a running score would give advance warning.","",
                  "[Metrics](metrics.csv) · [Paired differences](paired_differences.csv) · "
                  "[Window and label counts](cohorts.csv) · [Performance plot](window_performance.svg)"])
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=8)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    frame,folds=load_inputs()
    features=feature_data(frame,args.jobs)
    pred,frames=experiment(features,folds,args.jobs)
    tags=[k for k in pred if k[-1]=="observed"]
    analyses={}
    for tag in tags:
        key=(tag[0],tuple(map(tuple,frames[tag][KEY].to_numpy())))
        analyses.setdefault(key,tag)
    finished=Parallel(n_jobs=args.jobs,verbose=5)(delayed(bootstrap)(tag,pred[tag],
                    pred[(*tag[:2],"matched_60")],frames[tag]) for tag in analyses.values())
    results=dict(zip(analyses,finished))
    metrics,diffs,counts=[],[],[]
    for tag in tags:
        w,cohort,_=tag
        key=(w,tuple(map(tuple,frames[tag][KEY].to_numpy())))
        a,b=results[key]
        metrics.extend(r|{"cohort":cohort} for r in a)
        diffs.extend(r|{"cohort":cohort} for r in b)
        group=frames[tag]
        initial=frames[("60",cohort,"observed")]
        counts.append(dict(window=w,cohort=cohort,n=len(group),positives=int(group.label.sum()),
                           high_risk_lost_vs_60=int(initial.label.sum()-group.label.sum())))
    a,b,c=map(pd.DataFrame,(metrics,diffs,counts))
    for name,t in (("metrics",a),("paired_differences",b),("cohorts",c)):
        t.to_csv(OUT/f"{name}.csv",index=False)
    plot(a)
    findings(features,c,a,b)


if __name__=="__main__":
    main()

