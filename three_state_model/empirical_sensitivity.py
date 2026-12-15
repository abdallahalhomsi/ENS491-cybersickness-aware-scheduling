"""Sensitivity of empirically anchored Markov scenarios; not causal calibration."""
import csv
from pathlib import Path
from empirical_markov import BASELINE
from discomfort_markov import predict_next, validate_matrix
from sensitivity_analysis import tilt_matrix

STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
HORIZONS = (1, 3, 5)  # minutes, one update per 60 seconds
INITIAL = {
    'comfortable': (1., 0., 0.),
    'mild': (0., 1., 0.),
    'high': (0., 0., 1.),
    'mixed': (0.2, 0.5, 0.3),
}
REGIMES = {'good': -1., 'moderate': 0., 'poor': 1.}


def main():
    rows = []
    for strength in STRENGTHS:
        for regime, sign in REGIMES.items():
            tilt = sign * strength
            matrix = tilt_matrix(BASELINE, tilt)
            validate_matrix(matrix)
            for initial, belief in INITIAL.items():
                for minute in range(1, max(HORIZONS) + 1):
                    belief = predict_next(belief, matrix)
                    if minute in HORIZONS:
                        rows.append(dict(strength=strength, regime=regime,
                                         tilt=tilt, initial=initial, minutes=minute,
                                         p_comfortable=belief[0], p_mild=belief[1],
                                         p_high=belief[2],
                                         expected_severity=belief[1]+2*belief[2]))
    lookup = {(r['strength'], r['regime'], r['initial'], r['minutes']): r for r in rows}
    for initial in INITIAL:
        for minute in HORIZONS:
            reference = [lookup[0., r, initial, minute]['p_high'] for r in REGIMES]
            assert max(reference)-min(reference) < 1e-12
    out = Path(__file__).resolve().parent / 'validation_results' / 'empirical_network_sensitivity.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('SCENARIOS:', len(rows))
    print('ZERO-EFFECT CONTROL: PASSED')
    print('Mixed initial belief; High probability (%)')
    print('Strength  Minutes      Good  Moderate      Poor  Poor-Good (pp)')
    for strength in STRENGTHS:
        for minute in HORIZONS:
            g,m,p = [100*lookup[strength,r,'mixed',minute]['p_high'] for r in REGIMES]
            print(f'{strength:8.2f} {minute:8d} {g:9.2f} {m:9.2f} {p:9.2f} {p-g:14.2f}')
    print('SAVED:', out)
    print('IDENTIFIABILITY: Dense-FMS has no observed network regime or telemetry.')
    print('Baseline-only validation does not estimate the network tilt strength.')
    print('All nonzero network effects are assumed scenarios, not measured effects.')
    print('Predictions beyond the observed 180s window extrapolate a stationary matrix.')

if __name__ == '__main__':
    main()
