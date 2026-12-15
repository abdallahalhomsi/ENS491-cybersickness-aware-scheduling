"""Empirically anchored network-dependent Markov scenarios.
Network tilts are simulation assumptions, not measured effects.
"""
import json
from pathlib import Path
from discomfort_markov import classify_network, predict_next, validate_matrix
from sensitivity_analysis import tilt_matrix

MODEL_VERSION = 'three_state_v0.2_empirical'
BASELINE_FILE = Path(__file__).resolve().parent / 'fms_transitions_60s.json'
NETWORK_TILTS = {'good': -0.5, 'moderate': 0.0, 'poor': 0.5}

with BASELINE_FILE.open() as f:
    metadata = json.load(f)

if metadata['sample_interval_seconds'] != 60:
    raise ValueError('Expected a 60-second baseline')
if metadata['states'] != ['Comfortable (FMS 0)', 'Mild (FMS 1-6)', 'High (FMS 7-20)']:
    raise ValueError('Unexpected FMS state definitions')

BASELINE = tuple(tuple(row) for row in metadata['matrix_rows_current_cols_next'])
validate_matrix(BASELINE)
MATRICES = {name: tilt_matrix(BASELINE, tilt) for name, tilt in NETWORK_TILTS.items()}


def transition_matrix(delay_ms, expiry_ratio):
    return MATRICES[classify_network(delay_ms, expiry_ratio)]


def predict_from_telemetry(belief, delay_ms, expiry_ratio):
    return predict_next(belief, transition_matrix(delay_ms, expiry_ratio))


if __name__ == '__main__':
    print('MODEL:', MODEL_VERSION)
    print('INTERVAL: 60 seconds')
    print('EMPIRICAL BASELINE:')
    for row in BASELINE:
        print([round(x, 6) for x in row])
    belief = (0.2, 0.5, 0.3)
    for name, matrix in MATRICES.items():
        print('\nNETWORK:', name)
        print('TILT:', NETWORK_TILTS[name])
        for row in matrix:
            print([round(x, 6) for x in row])
        prediction = predict_next(belief, matrix)
        print('BELIEF:', [round(x, 6) for x in prediction])
        print('HIGH RISK:', round(prediction[2], 6))
    print('\nNetwork adjustments are simulation assumptions.')
