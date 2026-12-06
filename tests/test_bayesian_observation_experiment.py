import unittest
from unittest.mock import patch

import numpy as np

from src.estimation import RANBeliefEstimator
from src.estimation.bayesian_observation_experiment import correct_belief, replay
from src.estimation.compare_representations import GOOD, POOR, mixed_kernel
from src.markov.interface import initial_distribution
from src.markov.ran_prediction import RANObservation, predict_next


class TestBayesianObservationExperiment(unittest.TestCase):
    def setUp(self):
        self.prior = np.zeros(300)
        self.prior[[0, 100, 199, 200]] = [0.5, 0.1, 0.2, 0.2]

    def test_known_update_and_ratio_within_category(self):
        posterior = correct_belief(self.prior, [0.1, 0.5, 0.9])
        expected = np.zeros(300)
        expected[[0, 100, 199, 200]] = np.array([0.05, 0.05, 0.10, 0.18]) / 0.38
        np.testing.assert_allclose(posterior, expected, atol=1e-15, rtol=0)
        self.assertAlmostEqual(posterior.sum(), 1)

    def test_missing_and_flat_are_exact_no_ops(self):
        for likelihood in (None, [0.3] * 3, [np.nextafter(0, 1)] * 3):
            posterior = correct_belief(self.prior, likelihood)
            np.testing.assert_array_equal(posterior, self.prior)
            self.assertIsNot(posterior, self.prior)
        batch = np.tile(self.prior, (2, 1))
        posterior = correct_belief(batch, [[0.4] * 3, [0, 1, 0]])
        np.testing.assert_array_equal(posterior[0], self.prior)
        np.testing.assert_allclose(posterior[1, [100, 199]], [1 / 3, 2 / 3])

    def test_invalid_and_impossible_likelihoods(self):
        for likelihood in ([1, 2, 0], [-1, 1, 1], [np.nan, 1, 1], [1, 1], [0, 0, 0]):
            with self.subTest(likelihood=likelihood), self.assertRaises(ValueError):
                correct_belief(self.prior, likelihood)
        with self.assertRaisesRegex(ValueError, "zero probability"):
            correct_belief(np.eye(300)[0], [0, 1, 1])
        with self.assertRaises(ValueError):
            correct_belief(self.prior * 0.99)

    def test_subnormal_probability_product_does_not_underflow(self):
        tiny = np.nextafter(0, 1)
        prior = np.zeros(300)
        prior[[0, 100]] = [1, tiny]
        posterior = correct_belief(prior, [0, tiny, 0])
        np.testing.assert_array_equal(posterior, np.eye(300)[100])

    def test_flat_replay_and_causal_observation_processing(self):
        trace = [GOOD, POOR, POOR]
        kernels = {obs: mixed_kernel(300, obs) for obs in set(trace)}
        first = np.array([[-1, 0, 0], [-1, -1, 1]])
        changed_later = first.copy()
        changed_later[:, 2] = 2
        baseline = replay(trace, kernels, first)
        flat = replay(trace, kernels, first, 1 / 3)
        original = replay(trace, kernels, first, 0.85)
        later = replay(trace, kernels, changed_later, 0.85)
        for expected, actual in zip(baseline, flat):
            np.testing.assert_array_equal(actual, expected)
        for expected, actual in zip(original, later):
            np.testing.assert_array_equal(actual[:, :2], expected[:, :2])
        self.assertFalse(np.array_equal(original[0][:, 2], later[0][:, 2]))
        np.testing.assert_array_equal(original[0][1, :2], baseline[0][1, :2])

    def test_production_interface_cannot_receive_synthetic_observations(self):
        estimator = RANBeliefEstimator(delay_reference_ms=50)
        estimator.initialize_user("session", timestamp_s=0)
        kwargs = {"timestamp_s": 1, "delay_ms": 20, "deadline_expiry_ratio": 0.3}
        for name in ("synthetic_report", "likelihood", "true_sickness"):
            with self.subTest(name=name), self.assertRaises(TypeError):
                estimator.update_user("session", **kwargs, **{name: 0})
        with patch(
            "src.estimation.bayesian_observation_experiment.correct_belief",
            side_effect=AssertionError("Offline correction called in production"),
        ):
            self.assertEqual(estimator.update_user("session", **kwargs).timestamp_s, 1)
        expected = predict_next(initial_distribution(), RANObservation(0.4, 0.3))
        np.testing.assert_array_equal(estimator.get_belief("session"), expected["distribution"])
