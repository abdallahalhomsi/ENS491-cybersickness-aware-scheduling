"""Audit Dense-FMS motion proxies; no parameter fitting or source changes."""
import argparse
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd


def summary(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return dict(zip(('min','p05','median','p95','max'), map(float, np.percentile(x,[0,5,50,95,100]))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset_zip')
    p.add_argument('--output-dir', default='three_state_model/validation_results')
    args = p.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, intervals, accs, gyros, changes = [], [], [], [], []
    traces = defaultdict(list)
    with zipfile.ZipFile(args.dataset_zip) as z:
        names = sorted(n for n in z.namelist() if '/dataset/' in n.lower() and n.lower().endswith('.csv'))
        for name in names:
            filename = Path(name).name
            match = re.match(r'^(PA\d+)_', filename, re.I)
            if not match:
                raise ValueError('Unexpected filename: ' + filename)
            pid = match.group(1).upper()
            # First 8 documented numeric columns. Preserve original row order.
            raw = pd.read_csv(io.BytesIO(z.read(name)), header=None, usecols=range(8))
            a = raw.apply(pd.to_numeric, errors='coerce').to_numpy(float)
            # Use the first 420 rows and the existing 180-second analysis window.
            a = a[:420]
            valid_time = np.isfinite(a[:,0]) & (a[:,0]>=0) & (a[:,0]<=180)
            a = a[valid_time]
            t, f = a[:,0], a[:,1]
            valid = np.isfinite(a).all(axis=1) & (f>=0) & (f<=20)
            dt = np.diff(t)
            pair = valid[:-1] & valid[1:] & (dt>=0.25) & (dt<=0.75)
            acc = np.linalg.norm(a[:,2:5],axis=1)
            gyro = np.linalg.norm(a[:,5:8],axis=1)
            intervals.extend(dt.tolist())
            accs.extend(acc[valid].tolist())
            gyros.extend(gyro[valid].tolist())
            df = np.diff(f)[pair]
            changes.extend(df.tolist())
            rows.append(dict(session=filename, filename_id=pid, rows_in_window=len(a), valid_rows=int(valid.sum()), invalid_rows=int((~valid).sum()), nonpositive_dt=int((dt<=0).sum()), usable_adjacent_pairs=int(pair.sum()), median_dt=float(np.median(dt)) if len(dt) else None, acceleration_mean=float(np.mean(acc[valid])) if valid.any() else None, acceleration_sd=float(np.std(acc[valid])) if valid.any() else None, angular_velocity_mean=float(np.mean(gyro[valid])) if valid.any() else None, angular_velocity_sd=float(np.std(gyro[valid])) if valid.any() else None, unchanged_fms_fraction=float(np.mean(df==0)) if len(df) else None))
            # Compare first 30 valid, chronologically ordered seconds, aligned by time.
            # No interpolation across gaps > 0.75 seconds. Only use the earliest 30s.
            b = a[valid]
            if len(b)>1 and np.all(np.diff(b[:,0])>0):
                grid = np.arange(1.,30.01,0.5)
                idx = np.searchsorted(b[:,0],grid)
                right = np.clip(idx,0,len(b)-1); left=np.clip(idx-1,0,len(b)-1)
                good = (idx>0)&(idx<len(b))&((b[right,0]-b[left,0])<=.75)
                if good.all():
                    vals = np.column_stack([np.interp(grid,b[:,0],b[:,j]) for j in range(5,8)])
                    condition = re.sub(r'_\d{1,2}_\d{2}_\d{2}_(?:AM|PM)$','',filename[:-4],flags=re.I)
                    condition = re.sub(r'^PA\d+_','',condition,flags=re.I).lower()
                    traces[condition].append((pid,vals))
    comparisons=[]
    for condition, group in sorted(traces.items()):
        errors=[]
        for (id1,x),(id2,y) in combinations(group,2):
            if id1==id2: continue
            scale=np.sqrt(np.mean((x*x+y*y)/2))
            if scale>1e-12:
                errors.append(float(np.sqrt(np.mean((x-y)**2))/scale))
        if errors:
            comparisons.append(dict(condition=condition, sessions=len(group), cross_id_pairs=len(errors), median_relative_rmse=float(np.median(errors)), fraction_below_0_05=float(np.mean(np.array(errors)<.05))))
    df=pd.DataFrame(rows)
    df.to_csv(out/'motion_audit_sessions.csv',index=False)
    pd.DataFrame(comparisons,columns=['condition','sessions','cross_id_pairs','median_relative_rmse','fraction_below_0_05']).to_csv(out/'motion_audit_trajectory_similarity.csv',index=False)
    result=dict(sessions=len(rows),filename_ids=int(df.filename_id.nunique()),rows_in_window=int(df.rows_in_window.sum()),invalid_rows=int(df.invalid_rows.sum()),nonpositive_dt=int(df.nonpositive_dt.sum()),usable_adjacent_pairs=int(df.usable_adjacent_pairs.sum()),timestamp_gap_seconds=summary(intervals),acceleration_magnitude=summary(accs),angular_velocity_magnitude=summary(gyros),fms_change=summary(changes),unchanged_fms_fraction=float(np.mean(np.array(changes)==0)) if changes else None,trajectory_comparisons=comparisons,limitations=['Motion units and physical provenance not established by this audit.','Similarity is descriptive and does not establish whether motion is headset or scripted.','Filename IDs are grouping keys, not independently verified participant identities.','Adjacent pair filter is provisional; actual elapsed time must be retained in calibration.'])
    (out/'motion_audit_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False))
    print('SAVED:',out/'motion_audit_sessions.csv',out/'motion_audit_trajectory_similarity.csv',out/'motion_audit_summary.json')

if __name__=='__main__':
    main()
