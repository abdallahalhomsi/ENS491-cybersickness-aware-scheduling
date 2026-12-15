"""Extended participant-grouped validation of FMS transitions."""
import argparse
import csv
import json
import random
from pathlib import Path
from validate_fms_participants import (
    STATES, load_sessions, count_pairs, model_markov,
    model_independent, model_persistence, evaluate,
)


def empty_metrics():
    return dict(n=0, nll_sum=0., correct=0., brier_sum=0.,
                high_brier_sum=0., tp=0, fp=0, fn=0, tn=0)


def accumulate(metrics, model, counts):
    n, nll, accuracy, brier = evaluate(model, counts)
    metrics['n'] += n
    metrics['nll_sum'] += n * nll
    metrics['correct'] += n * accuracy
    metrics['brier_sum'] += n * brier
    for i in range(3):
        predicted_high = max(range(3), key=lambda j: model[i][j]) == 2
        probability_high = model[i][2]
        for j in range(3):
            count = counts[i][j]
            actual_high = j == 2
            metrics['high_brier_sum'] += count * (probability_high - int(actual_high)) ** 2
            key = ('tp' if actual_high else 'fp') if predicted_high else ('fn' if actual_high else 'tn')
            metrics[key] += count


def safe_divide(a, b):
    return a / b if b else None


def summarize(name, metrics):
    n = metrics['n']
    tp, fp, fn, tn = (metrics[k] for k in ('tp', 'fp', 'fn', 'tn'))
    return {
        'model': name, 'transitions': n,
        'mean_nll': None if name == 'Persistence' else metrics['nll_sum'] / n,
        'accuracy': metrics['correct'] / n,
        'brier': metrics['brier_sum'] / n,
        'high_brier': metrics['high_brier_sum'] / n,
        'high_precision': safe_divide(tp, tp + fp),
        'high_recall': safe_divide(tp, tp + fn),
        'high_f1': safe_divide(2 * tp, 2 * tp + fp + fn),
        'high_tp': tp, 'high_fp': fp, 'high_fn': fn, 'high_tn': tn,
        'actual_high_count': tp + fn, 'predicted_high_count': tp + fp,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset_zip')
    parser.add_argument('--interval', type=int, choices=(30, 60, 90), default=60)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--output-dir', default='three_state_model/validation_results')
    args = parser.parse_args()
    sessions, total_csv = load_sessions(args.dataset_zip, args.interval)
    ids = sorted(sessions)
    if not 2 <= args.folds <= len(ids):
        raise ValueError('Invalid number of folds')
    random.Random(args.seed).shuffle(ids)
    fold_ids = [ids[i::args.folds] for i in range(args.folds)]
    aggregate = {name: empty_metrics() for name in ('Markov', 'Unconditional', 'Persistence')}
    total_counts = [[0] * 3 for _ in range(3)]
    for k, test_ids in enumerate(fold_ids):
        train_ids = [pid for idx, group in enumerate(fold_ids) if idx != k for pid in group]
        assert set(test_ids).isdisjoint(train_ids)
        train_counts = count_pairs(sessions, train_ids)
        test_counts = count_pairs(sessions, test_ids)
        models = {'Markov': model_markov(train_counts),
                  'Unconditional': model_independent(train_counts),
                  'Persistence': model_persistence(train_counts)}
        for name, model in models.items():
            accumulate(aggregate[name], model, test_counts)
        for i in range(3):
            for j in range(3):
                total_counts[i][j] += test_counts[i][j]
        print(f'Fold {k+1}: train IDs={len(train_ids)}, test IDs={len(test_ids)}, transitions={sum(map(sum, test_counts))}')
    results = [summarize(name, metrics) for name, metrics in aggregate.items()]
    print('\nTOTAL CSVs:', total_csv)
    print('USABLE PARTICIPANTS:', len(ids))
    print('USABLE SESSIONS:', sum(map(len, sessions.values())))
    print('INTERVAL:', args.interval, 's')
    print('HELD-OUT TRANSITIONS:', sum(map(sum, total_counts)))
    print('\nOBSERVED TRANSITION COUNTS')
    print(f'{"From / To":<15}' + ''.join(f'{s:>15}' for s in STATES))
    for state, row in zip(STATES, total_counts):
        print(f'{state:<15}' + ''.join(f'{n:>15}' for n in row))
    print('\nEXTENDED MODEL RESULTS')
    for result in results:
        print('\n' + result['model'])
        for key, value in result.items():
            if key != 'model':
                display = 'N/A' if value is None else f'{value:.4f}' if isinstance(value, float) else str(value)
                print(f'  {key:<22} {display}')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f'extended_validation_{args.interval}s.csv'
    json_path = output_dir / f'extended_validation_{args.interval}s.json'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    payload = dict(interval_seconds=args.interval, folds=args.folds, seed=args.seed,
                   smoothing_alpha=0.5, total_csvs=total_csv, usable_participants=len(ids),
                   usable_sessions=sum(map(len, sessions.values())),
                   held_out_transitions=sum(map(sum, total_counts)), states=list(STATES),
                   transition_counts=total_counts, models=results,
                   high_class_decision_rule='multiclass_argmax',
                   limitation='Within-session FMS transitions evaluated on held-out participants. Network-induced effects are not estimated or validated.')
    with json_path.open('w') as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print('\nSAVED:', csv_path)
    print('SAVED:', json_path)
    print('\nCAUTION: Network-induced sickness effects are not validated by this experiment.')


if __name__ == '__main__':
    main()
