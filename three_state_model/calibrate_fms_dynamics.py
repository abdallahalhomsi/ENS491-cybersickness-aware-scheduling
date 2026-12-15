"""Grouped evaluation of proxy FMS drift models; not latent-state calibration."""
import sys, zipfile, re, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HORIZONS = (1, 30, 60)
OUT = Path(__file__).resolve().parent / 'validation_results'

def load(path):
    sessions = []
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if '/dataset/' not in name.lower() or not name.lower().endswith('.csv'):
                continue
            pid = re.match(r'^(PA\d+)_', Path(name).name, re.I)
            if not pid:
                raise ValueError(name)
            a = pd.read_csv(z.open(name), header=None, usecols=range(8)).apply(pd.to_numeric, errors='coerce').to_numpy(float)
            # Keep invalid rows as breaks rather than bridging over them.
            valid = np.isfinite(a).all(axis=1) & (a[:,0]>=0) & (a[:,0]<=180) & (a[:,1]>=0) & (a[:,1]<=20)
            t = a[:,0]; y = a[:,1]/20
            m = np.linalg.norm(a[:,2:5],axis=1)
            start = 0
            for i in range(len(a)+1):
                if i == len(a) or not valid[i] or (i>start and not 0 < t[i]-t[i-1] <= 1):
                    if i-start>=2:
                        sessions.append((pid.group(1).upper(), name, t[start:i], y[start:i], m[start:i]))
                    start = i if i<len(a) and valid[i] else i+1
    return sessions

def pairs(sessions, scale):
    return tuple(np.concatenate(parts) for parts in zip(*[(y[:-1],y[1:],np.diff(t),np.clip(m[:-1]/scale,0,1)) for _,_,t,y,m in sessions]))

def fit(data, motion):
    x,y,dt,m = data
    def residual(p):
        drift = p[0]-p[1]*x+(p[2]*m if motion else 0)
        return np.clip(x+dt*drift,0,1)-y
    n=3 if motion else 2
    result=least_squares(residual,np.zeros(n),bounds=([-1,0]+([-1] if motion else []),[1,1]+([1] if motion else [])))
    if not result.success: raise RuntimeError(result.message)
    return result.x, float(np.sqrt(np.mean(residual(result.x)**2/dt)))

def forecast(x, m, dt, p):
    # Hold starting motion constant: no future motion leakage.
    a=p[0]+(p[2]*m if len(p)==3 else 0); r=p[1]
    if r<1e-9: return np.clip(x+a*dt,0,1)
    return np.clip(x*np.exp(-r*dt)+a*(-np.expm1(-r*dt))/r,0,1)

def evaluate(sessions, scale, models):
    rows=[]
    for pid,name,t,y,m in sessions:
        for h in HORIZONS:
            target=t+h; j=np.searchsorted(t,target); right=np.minimum(j,len(t)-1); left=np.maximum(j-1,0)
            j=np.where(abs(t[left]-target)<=abs(t[right]-target),left,right)
            keep=(j>np.arange(len(t))) & (abs(t[j]-target)<=0.30) & (target<=t[-1])
            if not keep.any(): continue
            x=y[keep]; actual=y[j[keep]]; dt=t[j[keep]]-t[keep]; motion=np.clip(m[keep]/scale,0,1)
            for name_model,p in models.items():
                pred=x if p is None else forecast(x,motion,dt,p)
                err=(pred-actual)*20
                rows.append(dict(pid=pid, horizon_s=h,model=name_model,n=len(err),abs_sum=float(abs(err).sum()),sq_sum=float((err**2).sum())))
    return rows

def main():
    sessions=load(sys.argv[1]); ids=sorted({s[0] for s in sessions}); print('IDS:',len(ids),'SEGMENTS:',len(sessions))
    rng=np.random.default_rng(2026); folds=np.array_split(rng.permutation(ids),5)
    rows=[]; params=[]
    for k,test in enumerate(folds,1):
        held=set(test); train=[s for s in sessions if s[0] not in held]; val=[s for s in sessions if s[0] in held]
        scale=max(float(np.percentile(np.concatenate([s[4] for s in train]),95)),1e-12)
        data=pairs(train,scale); base,bs=fit(data,False); motion,ms=fit(data,True)
        params.append(dict(fold=k,train_ids=len(ids)-len(held),test_ids=len(held),motion_scale=scale,baseline=base.tolist(),motion=motion.tolist(),baseline_residual_sd_proxy=bs,motion_residual_sd_proxy=ms))
        rows.extend(dict(fold=k,**r) for r in evaluate(val,scale,{'persistence':None,'baseline':base,'motion':motion}))
        print('FOLD',k,'BASE',base,'MOTION',motion,flush=True)
    df=pd.DataFrame(rows); summary=df.groupby(['horizon_s','model'])[['n','abs_sum','sq_sum']].sum().reset_index(); summary['mae_fms']=summary.abs_sum/summary.n; summary['rmse_fms']=np.sqrt(summary.sq_sum/summary.n)
    OUT.mkdir(exist_ok=True); df.to_csv(OUT/'fms_dynamics_group_errors.csv',index=False); summary.to_csv(OUT/'fms_dynamics_metrics.csv',index=False)
    scale=max(float(np.percentile(np.concatenate([s[4] for s in sessions]),95)),1e-12); data=pairs(sessions,scale); b,bs=fit(data,False); m,ms=fit(data,True)
    result={'fold_parameters':params,'full_data_candidate':{'motion_scale':scale,'baseline':b.tolist(),'motion':m.tolist(),'baseline_residual_sd_proxy':bs,'motion_residual_sd_proxy':ms},'parameter_order':['net_intercept','state_damping','acceleration_proxy_coefficient (motion model only)'],'limitations':['FMS/20 is an observed proxy, not verified latent burden','Residual variability includes measurement and discretization error','Motion is held constant at forecast origin; acceleration provenance unknown','No network coefficients estimated','Fit uses clipped adjacent-step least squares; forecast uses continuous drift solution, not full stochastic kernel','Overlapping predictions are not independent']}
    (OUT/'fms_dynamics_parameters.json').write_text(json.dumps(result,indent=2)); print(summary[['horizon_s','model','n','mae_fms','rmse_fms']].to_string(index=False)); print('FULL DATA CANDIDATE:',result['full_data_candidate']); print('SAVED:',OUT)
if __name__=='__main__': main()
