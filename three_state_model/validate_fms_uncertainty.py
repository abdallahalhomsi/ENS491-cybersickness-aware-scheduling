"""Paired participant-cluster bootstrap of fixed out-of-fold predictions."""
import argparse
import csv
import json
import random
from pathlib import Path
from validate_fms_participants import (load_sessions, count_pairs, model_markov,
    model_independent, evaluate)

METRICS = ('mean_nll', 'brier', 'high_brier')

def scores(model, counts):
    n, nll, _, brier = evaluate(model, counts)
    high = sum(counts[i][j] * (model[i][2] - int(j == 2))**2
               for i in range(3) for j in range(3)) / n
    return n, (nll, brier, high)

def quantile(values, p):
    ordered = sorted(values)
    x = (len(ordered)-1)*p
    lo = int(x)
    hi = min(lo+1, len(ordered)-1)
    return ordered[lo] + (x-lo)*(ordered[hi]-ordered[lo])

def run(sessions, folds=5, seed=2026, replicates=5000):
    ids = sorted(sessions)
    if not 2 <= folds <= len(ids) or replicates < 2:
        raise ValueError('Invalid folds or bootstrap replicate count')
    random.Random(seed).shuffle(ids)
    groups = [ids[i::folds] for i in range(folds)]
    records = []
    for k, test in enumerate(groups):
        train = [pid for idx, group in enumerate(groups) if idx != k for pid in group]
        assert set(train).isdisjoint(test)
        counts = count_pairs(sessions, train)
        markov, baseline = model_markov(counts), model_independent(counts)
        for pid in test:
            test_counts = count_pairs(sessions, [pid])
            n, m = scores(markov, test_counts)
            _, b = scores(baseline, test_counts)
            records.append((n, tuple(n*(bv-mv) for mv,bv in zip(m,b))))
    assert len(records) == len(ids)
    def difference(sample):
        n = sum(r[0] for r in sample)
        return [sum(r[1][j] for r in sample)/n for j in range(len(METRICS))]
    point = difference(records)
    rng = random.Random(seed+1)
    draws = [[] for _ in METRICS]
    for _ in range(replicates):
        sample = rng.choices(records, k=len(records))
        for j, d in enumerate(difference(sample)):
            draws[j].append(d)
    return [dict(metric=metric, baseline_minus_markov=point[j],
                 ci_lower=quantile(draws[j], .025), ci_upper=quantile(draws[j], .975))
            for j,metric in enumerate(METRICS)]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset_zip')
    p.add_argument('--interval', type=int, choices=(30,60,90), default=60)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--replicates', type=int, default=5000)
    p.add_argument('--output-dir', default='three_state_model/validation_results')
    a = p.parse_args()
    sessions,total_csv = load_sessions(a.dataset_zip,a.interval)
    results = run(sessions,a.folds,a.seed,a.replicates)
    n = sum(map(sum,count_pairs(sessions,sessions)))
    print(f'Interval: {a.interval}s | Participants: {len(sessions)} | Transitions: {n}')
    print('Paired improvement (unconditional minus Markov); positive favors Markov')
    for r in results:
        print(f"{r['metric']:15s} {r['baseline_minus_markov']:.6f}  95% CI [{r['ci_lower']:.6f}, {r['ci_upper']:.6f}]")
    limitation = ('Participant-cluster percentile bootstrap of fixed out-of-fold predictions; '
                  'does not refit models or capture all training/fold-assignment uncertainty. '
                  'Not evidence of network-induced effects.')
    payload = dict(interval_seconds=a.interval,participants=len(sessions),transitions=n,
                   total_csvs=total_csv,folds=a.folds,seed=a.seed,bootstrap_seed=a.seed+1,
                   replicates=a.replicates,results=results,limitation=limitation)
    out = Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    stem = out / f'uncertainty_{a.interval}s'
    with stem.with_suffix('.json').open('w') as f: json.dump(payload,f,indent=2)
    with stem.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    print(limitation)
    print('SAVED:',stem.with_suffix('.json'),stem.with_suffix('.csv'))

if __name__ == '__main__': main()
