import unittest

import numpy as np

from src.estimation.uncertain_belief import (
    MODELS,
    TYPE_WEIGHTS,
    UncertainPredictor,
    motion_transition,
    summarize,
)
from src.estimation.validate_uncertainty import score
from src.markov.interface import burden_grid, initial_distribution
from src.markov.ran_prediction import MOTION_WEIGHTS, RANObservation, predict_next


class TestUncertainBelief(unittest.TestCase):
    def test_summary_for_two_known_atoms(self):
        edges, centers = burden_grid()
        belief = np.zeros(300)
        belief[[0, -1]] = (0.25, 0.75)
        result = summarize(belief)
        expected_variance = 0.25 * 0.75 * (centers[-1] - centers[0]) ** 2
        self.assertEqual(result.state_probabilities, (0.25, 0, 0.75))
        self.assertAlmostEqual(result.mean, 0.25 * centers[0] + 0.75 * centers[-1])
        self.assertAlmostEqual(result.variance, expected_variance)
        self.assertAlmostEqual(result.standard_deviation, np.sqrt(expected_variance))
        self.assertAlmostEqual(result.entropy_nats, -0.25 * np.log(0.25) - 0.75 * np.log(0.75))
        self.assertEqual(result.quantiles, (centers[0], centers[-1], centers[-1]))
        self.assertEqual(result.interval_90, (edges[0], edges[-1]))
        self.assertEqual(summarize(initial_distribution()).entropy_nats, 0.0)

    def test_fixed_matches_integration_prediction(self):
        model = UncertainPredictor("fixed")
        expected = initial_distribution()
        for observation in (RANObservation(0, 0), RANObservation(0.8, 0.7)) * 2:
            expected = predict_next(expected, observation)["distribution"]
            np.testing.assert_allclose(model.update(observation), expected, atol=1e-14, rtol=0)

    def test_persistent_type_uses_same_type_kernel_across_windows(self):
        observation = RANObservation(0.4, 0.3)
        persistent = UncertainPredictor("persistent_type")
        redrawn = UncertainPredictor("redrawn")
        kernels = persistent.build_kernel(observation)
        prior = initial_distribution()
        expected = sum(w * (prior @ kernel @ kernel) for w, kernel in zip(TYPE_WEIGHTS, kernels))
        expected_redrawn = prior @ redrawn.build_kernel(observation) @ redrawn.build_kernel(observation)
        np.testing.assert_allclose(persistent.update(observation), redrawn.update(observation), atol=1e-14)
        np.testing.assert_allclose(persistent.update(observation), expected, atol=1e-14)
        actual_redrawn = redrawn.update(observation)
        np.testing.assert_allclose(actual_redrawn, expected_redrawn, atol=1e-14)
        self.assertGreater(np.abs(actual_redrawn - expected).sum(), 1e-5)

    def test_motion_joint_update_and_stationary_prior(self):
        transition = motion_transition()
        np.testing.assert_allclose(np.asarray(MOTION_WEIGHTS) @ transition, MOTION_WEIGHTS)
        np.testing.assert_allclose(motion_transition(0), np.tile(MOTION_WEIGHTS, (3, 1)))
        observation = RANObservation(0.4, 0.3)
        predictor = UncertainPredictor("persistent_motion")
        kernels = predictor.build_kernel(observation)
        prior = initial_distribution()
        expected = sum(
            MOTION_WEIGHTS[i] * transition[i, j] * (prior @ kernels[i] @ kernels[j])
            for i in range(3) for j in range(3)
        )
        np.testing.assert_allclose(
            predictor.update(observation), UncertainPredictor("fixed").update(observation), atol=1e-14
        )
        np.testing.assert_allclose(predictor.update(observation), expected, atol=1e-14)

    def test_all_models_conserve_mass_and_accept_only_network_inputs(self):
        for model in MODELS:
            predictor = UncertainPredictor(model)
            with self.subTest(model=model), self.assertRaises(TypeError):
                predictor.update(object())
            with self.subTest(model=model), self.assertRaises(TypeError):
                predictor.update(RANObservation(0, 0), actual_motion=0)
            for second in range(8):
                belief = predictor.update(RANObservation(second / 8, 0.2))
                self.assertTrue(np.all(belief >= 0))
                self.assertAlmostEqual(belief.sum(), 1.0, places=14)
                belief.fill(0)

    def test_scoring_on_simple_known_forecast(self):
        belief = np.zeros(300)
        belief[[0, -1]] = (0.25, 0.75)
        metrics, _ = score([summarize(belief)], np.array([[1.0], [1.0], [1.0], [0.0]]))
        self.assertAlmostEqual(metrics["brier"], 0.375)
        self.assertAlmostEqual(metrics["log_loss"], -(3 * np.log(0.75) + np.log(0.25)) / 4)
        self.assertEqual(metrics["interval_90_coverage"], 1.0)
        self.assertAlmostEqual(metrics["macro_ece"], 0.0)
