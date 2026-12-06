import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.estimation.alternative_belief import CENTERS, EDGES, ParticlePredictor, startup_priors
from src.estimation.compare_alternatives import grid_rollout
from src.estimation.compare_representations import GOOD, POOR, mixed_kernel
from src.markov.dynamics import Exposure, latent_step
from src.markov.interface import initial_distribution
from src.markov.public_parameters import SCENARIO_PARAMS
from src.markov.ran_prediction import MOTION_LEVELS, predict_next


class TestAlternativeBelief(unittest.TestCase):
    def test_startup_priors_and_class_masses(self):
        priors = startup_priors()
        np.testing.assert_array_equal(priors["baseline"], initial_distribution())
        for name, mild in (
            ("baseline", 0), ("broad_comfortable", 0), ("some_mild", 0.2),
            ("startup_mixture", 0.1),
        ):
            prior = priors[name]
            self.assertTrue(np.all(prior >= 0))
            np.testing.assert_allclose(
                prior.reshape(3, 100).sum(axis=1), [1 - mild, mild, 0], atol=1e-14
            )

    def test_grid_rollout_matches_existing_predictor_for_each_prior(self):
        trace = [GOOD, POOR, GOOD]
        kernels = {obs: mixed_kernel(300, obs) for obs in set(trace)}
        for prior in startup_priors().values():
            path = grid_rollout(trace, prior, kernels)
            expected = prior
            for actual, observation in zip(path[1:], trace):
                expected = predict_next(expected, observation)["distribution"]
                np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)

    def test_particle_steps_match_shared_scalar_dynamics_including_clipping(self):
        starts = CENTERS[[0, 150, -1]]
        regime_indices = np.arange(3)
        innovations = np.array([-10.0, 0.25, 10.0])
        draws = Mock()
        draws.choice.side_effect = [starts, regime_indices]
        draws.standard_normal.return_value = innovations
        with patch("src.estimation.alternative_belief.np.random.default_rng", return_value=draws):
            prediction = ParticlePredictor(3, seed=1).update(POOR)
        truth_rng = Mock()
        truth_rng.normal.side_effect = innovations
        burden = [
            latent_step(float(z), Exposure(motion=m, delay=POOR.delay, expiry=POOR.expiry),
                        SCENARIO_PARAMS, truth_rng)
            for z, m in zip(starts, MOTION_LEVELS)
        ]
        expected = np.histogram(burden, bins=EDGES)[0] / 3
        np.testing.assert_array_equal(prediction, expected)
        self.assertEqual(burden[0], 0)
        self.assertEqual(burden[-1], 1)

    def test_particle_replay_is_causal_and_reproducible(self):
        left, right = (ParticlePredictor(256, seed=1) for _ in range(2))
        for _ in range(60):
            belief = left.update(GOOD)
            np.testing.assert_array_equal(belief, right.update(GOOD))
            self.assertTrue(np.all(np.isfinite(belief) & (belief >= 0)))
            self.assertAlmostEqual(belief.sum(), 1)
        self.assertFalse(np.array_equal(left.update(POOR), right.update(GOOD)))

    def test_rejects_privileged_inputs_and_invalid_configuration(self):
        with self.assertRaises(ValueError):
            ParticlePredictor(0, seed=1)
        with self.assertRaises(ValueError):
            ParticlePredictor(10, seed=1, initial_belief=np.zeros(300))
        predictor = ParticlePredictor(10, seed=1)
        with self.assertRaises(TypeError):
            predictor.update(Exposure(motion=0.5))
        for key in ("actual_motion", "true_state", "hidden_parameters", "future_measurements"):
            with self.subTest(key=key), self.assertRaises(TypeError):
                predictor.update(GOOD, **{key: 1})
