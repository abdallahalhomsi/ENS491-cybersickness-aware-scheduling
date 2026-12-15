
import unittest

from discomfort_markov import (
    MATRICES,
    validate_matrix,
    classify_network,
    transition_matrix,
    predict_next,
    predict_from_telemetry
)


class TestThreeStateModel(unittest.TestCase):

    def test_matrices_are_valid(self):
        for matrix in MATRICES.values():
            validate_matrix(matrix)
            self.assertEqual(len(matrix), 3)
            self.assertTrue(
                all(len(row) == 3 for row in matrix)
            )

    def test_expected_regimes(self):
        self.assertEqual(
            classify_network(15, 0.01),
            "good"
        )

        self.assertEqual(
            classify_network(35, 0.03),
            "moderate"
        )

        self.assertEqual(
            classify_network(60, 0.08),
            "poor"
        )

    def test_bad_expiry_overrides_good_delay(self):
        self.assertEqual(
            classify_network(10, 0.15),
            "poor"
        )

    def test_bad_delay_overrides_good_expiry(self):
        self.assertEqual(
            classify_network(80, 0.00),
            "poor"
        )

    def test_threshold_boundaries(self):
        self.assertEqual(
            classify_network(20, 0.02),
            "good"
        )

        self.assertEqual(
            classify_network(50, 0.08),
            "moderate"
        )

    def test_initial_state_distribution(self):
        belief = (0.2, 0.5, 0.3)

        for matrix in MATRICES.values():

            result = predict_next(belief, matrix)

            self.assertAlmostEqual(
                sum(result),
                1.0
            )

            self.assertTrue(
                all(0 <= x <= 1 for x in result)
            )

    def test_identity_for_point_mass(self):

        for i in range(3):

            belief = tuple(
                float(j == i)
                for j in range(3)
            )

            result = predict_next(
                belief,
                MATRICES["good"]
            )

            self.assertEqual(
                result,
                MATRICES["good"][i]
            )

    def test_high_risk_increases_with_impairment(self):

        belief = (0.2, 0.5, 0.3)

        results = [
            predict_next(belief, MATRICES[name])[2]
            for name in ("good", "moderate", "poor")
        ]

        self.assertLess(results[0], results[1])
        self.assertLess(results[1], results[2])

    def test_missing_or_invalid_telemetry_rejected(self):

        invalid_inputs = [
            (-1, 0.01),
            (30, -0.01),
            (20, 1.01),
            (float("nan"), 0.01),
            (float("inf"), 0.2)
        ]

        for delay, expiry in invalid_inputs:

            with self.assertRaises(ValueError):
                transition_matrix(delay, expiry)

    def test_invalid_distribution_rejected(self):

        with self.assertRaises(ValueError):
            predict_next(
                (0.2, 0.2, 0.2),
                MATRICES["good"]
            )

    def test_invalid_transition_rejected(self):

        invalid_matrix = (
            (1.0, 0.0, 0.0),
            (0.0, 0.5, 0.4),
            (0.0, 0.0, 1.0)
        )

        with self.assertRaises(ValueError):
            validate_matrix(invalid_matrix)


if __name__ == "__main__":
    unittest.main()
