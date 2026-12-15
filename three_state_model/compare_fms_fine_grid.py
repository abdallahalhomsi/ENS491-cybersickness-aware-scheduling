"""Held-out comparison of FMS proxy models; not latent-state validation.
Run from repository root with dataset ZIP argument.
"""
import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import ndtr
from calibrate_fms_dynamics import load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.markov.interface import transition_kernel, burden_grid
from src.markov.dynamics import Exposure
from src.markov.public_parameters import MOTION_ONLY_PARAMS
from src.markov.ran_prediction import MOTION_LEVELS, MOTION_WEIGHTS

N = 300
HORIZONS = (30, 60)
OUT = Path(__file__).resolve().parent / 'validation_results'
EDGES, CENTERS = burden_grid(N)
# Boundaries halfway between integer FMS scores 0/1 and 6/7.
CUTS = np.array([0.025, 0.325])
COLLAPSE = np.eye(3)[np.searchsorted(CUTS, CENTERS, side='right')]

def states(y):
    return np.searchsorted(CUTS, y, side='right')

def observations(sessions, h):
    starts, ends = [], []
    for _, _, t, y, _ in sessions:
        target = t + h
        j = np.searchsorted(t, target)
        right = np.minimum(j, len(t)-1)
        left = np.maximum(j-1, 0)
        j = np.where(abs(t[left]-target)<=abs(t[right]-target), left, right)
        keep = (j > np.arange(len(t))) & (abs(t[j]-target)<=0.30) & (target<=t[-1])
        starts.append(y[keep]); ends.append(y[j[keep]])
    return np.concatenate(starts), np.concatenate(ends)

def candidate_kernel(a, r, sigma):
    mean = CENTERS + a - r*CENTERS
    cdf = ndtr((EDGES[None,1:-1]-mean[:,None])/sigma)
    k = np.diff(np.column_stack((np.zeros(N),cdf,np.ones(N))),axis=1)
    k = np.maximum(k,0)
    k /= k.sum(axis=1,keepdims=True)
    return k

def check(k):
    assert k.shape == (N,N) and np.isfinite(k).all() and (k>=0).all()
    assert np.allclose(k.sum(axis=1),1,atol=1e-10,rtol=0)

def score(p, y):
    assert np.isfinite(p).all() and (p>=-1e-12).all()
    assert np.allclose(p.sum(axis=1),1,atol=1e-9,rtol=0)
    n = len(y)
    return dict(n=n,nll_sum=float(-np.log(np.maximum(p[np.arange(n),y],1e-15)).sum()), brier_sum=float(((p-np.eye(3)[y])**2).sum()), correct=int((p.argmax(axis=1)==y).sum()))

def main():
    sessions = load(sys.argv[1])
    ids = sorted({s[0] for s in sessions})
    folds = np.array_split(np.random.default_rng(2026).permutation(ids),5)
    params = json.loads((OUT/'fms_dynamics_parameters.json').read_text())['fold_parameters']
    original = sum(float(w)*transition_kernel(Exposure(motion=float(m)), MOTION_ONLY_PARAMS,dt=1.0,n_bins=N) for m,w in zip(MOTION_LEVELS,MOTION_WEIGHTS))
    check(original)
    rows=[]
    for i,held in enumerate(folds,1):
        held=set(held); train=[s for s in sessions if s[0] not in held]; test=[s for s in sessions if s[0] in held]
        p=params[i-1]
        assert p['fold']==i and p['train_ids']==len(ids)-len(held) and p['test_ids']==len(held)
        a,r=p['baseline']; sigma=p['baseline_residual_sd_proxy']
        kernels={'original_motion_prior':original,'candidate_original_noise':candidate_kernel(a,r,0.012),'candidate_residual_proxy':candidate_kernel(a,r,sigma)}
        for k in kernels.values(): check(k)
        for h in HORIZONS:
            x,y=observations(test,h); y=states(y); sx=states(x)
            tx,ty=observations(train,h)
            counts=np.full((3,3),0.5); np.add.at(counts,(states(tx),states(ty)),1)
            direct=counts/counts.sum(axis=1,keepdims=True)
            preds={'direct_empirical':direct[sx], 'persistence':np.eye(3)[sx]}
            bins=np.minimum((x*N).astype(int),N-1)
            for name,k in kernels.items():
                probs=np.linalg.matrix_power(k,h) @ COLLAPSE
                preds[name]=probs[bins]
            for name,pred in preds.items(): rows.append(dict(fold=i,horizon_s=h,model=name,**score(pred,y)))
        print('FOLD',i,'PASSED',flush=True)
    frame=pd.DataFrame(rows)
    summary=frame.groupby(['horizon_s','model'])[['n','nll_sum','brier_sum','correct']].sum().reset_index()
    summary['nll']=summary.nll_sum/summary.n
    summary['brier']=summary.brier_sum/summary.n
    summary['accuracy']=summary.correct/summary.n
    OUT.mkdir(exist_ok=True)
    frame.to_csv(OUT/'fine_grid_fms_fold_metrics.csv',index=False)
    summary.to_csv(OUT/'fine_grid_fms_comparison.csv',index=False)
    print(summary[['horizon_s','model','n','nll','brier','accuracy']].round(6).to_string(index=False))
    print('SAVED:',OUT)
    print('FMS proxy only; original uses hypothetical motion prior and zero modeled network impairment.')
    print('Candidate noise values are scenarios; no network effects or latent process noise calibrated.')
    print('Model selection on these folds is exploratory, not independent confirmation.')
if __name__=='__main__': main()
