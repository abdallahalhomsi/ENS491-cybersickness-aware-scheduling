"""Regression tests for empirically anchored, hypothetical network scenarios."""
import unittest
import json
from empirical_markov import (
    BASELINE, BASELINE_FILE, MATRICES, NETWORK_TILTS,
    transition_matrix, predict_from_telemetry,
)
from discomfort_markov import validate_matrix, predict_next


class TestEmpiricalMarkov(unittest.TestCase):
    def test_baseline_metadata(self):
        with BASELINE_FILE.open() as f:
            data = json.load(f)
        self.assertEqual(data['sample_interval_seconds'], 60)
        self.assertEqual(data['states'], ['Comfortable (FMS 0)',
                         'Mild (FMS 1-6)', 'High (FMS 7-20)'])
        self.assertIs(data['network_effects_identified'], False)
        self.assertEqual(BASELINE, tuple(map(tuple, data['matrix_rows_current_cols_next'])))

    def test_all_matrices_valid(self):
        self.assertEqual(set(MATRICES), {'good', 'moderate', 'poor'})
        for matrix in (BASELINE, *MATRICES.values()):
            validate_matrix(matrix)

    def test_reference_scenario(self):
        self.assertEqual(NETWORK_TILTS['moderate'], 0.0)
        for a, b in zip(MATRICES['moderate'], BASELINE):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, places=12)

    def test_matrix_selection(self):
        for delay, expiry, regime in [(15, .01, 'good'), (35, .03, 'moderate'),
                                      (60, .08, 'poor'), (20, .02, 'good'),
                                      (50, .08, 'moderate'), (10, .15, 'poor'),
                                      (80, 0, 'poor')]:
            with self.subTest(delay=delay, expiry=expiry):
                self.assertEqual(transition_matrix(delay, expiry), MATRICES[regime])

    def test_high_risk_order_each_state(self):
        for i in range(3):
            self.assertLess(MATRICES['good'][i][2], MATRICES['moderate'][i][2])
            self.assertLess(MATRICES['moderate'][i][2], MATRICES['poor'][i][2])

    def test_belief_normalization(self):
        for belief in [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.), (.2, .5, .3)]:
            for delay, expiry in [(15, .01), (35, .03), (60, .08)]:
                result = predict_from_telemetry(belief, delay, expiry)
                self.assertAlmostEqual(sum(result), 1., places=12)
                self.assertTrue(all(0 <= p <= 1 for p in result))

    def test_prediction_matches_matrix_product(self):
        belief = (.2, .5, .3)
        for delay, expiry in [(15, .01), (35, .03), (60, .08)]:
            matrix = transition_matrix(delay, expiry)
            expected = tuple(sum(belief[i] * matrix[i][j] for i in range(3)) for j in range(3))
            for actual, target in zip(predict_from_telemetry(belief, delay, expiry), expected):
                self.assertAlmostEqual(actual, target, places=12)

    def test_point_mass(self):
        for matrix in MATRICES.values():
            for i in range(3):
                belief = tuple(float(i == j) for j in range(3))
                self.assertEqual(predict_next(belief, matrix), matrix[i])

    def test_invalid_telemetry(self):
        for delay, expiry in [(-1, .01), (20, -1), (20, 1.01), (float('nan'), .01),
                              (float('inf'), .01), (20, float('nan'))]:
            with self.subTest(delay=delay, expiry=expiry):
                with self.assertRaises(ValueError):
                    transition_matrix(delay, expiry)

    def test_invalid_belief(self):
        for belief in [(0.2, 0.2, 0.2), (-.1, .5, .6), (1., 0.), (float('nan'), 0., 1.)]:
            with self.subTest(belief=belief):
                with self.assertRaises(ValueError):
                    predict_from_telemetry(belief, 15, .01)


if __name__ == '__main__':
    unittest.main()
