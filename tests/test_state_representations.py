import unittest
from itertools import product

import numpy as np

from src.estimation.compare_representations import (
    GOOD,
    MILD,
    POOR,
    RESOLUTIONS,
    centers_and_groups,
    four_state_kernel,
    mixed_kernel,
    simulate,
)
from src.markov.dynamics import DynamicsParameters, Exposure
from src.markov.interface import initial_distribution
from src.markov.public_parameters import MOTION_ONLY_PARAMS
from src.markov.ran_prediction import predict_next


class TestStateRepresentations(unittest.TestCase):
    def test_four_state_centers_projection_and_deterministic_boundaries(self):
        centers, groups = centers_and_groups(4)
        np.testing.assert_allclose(centers, [1 / 6, 5 / 12, 7 / 12, 5 / 6])
        np.testing.assert_array_equal(groups, [0, 1, 1, 2])
        params = DynamicsParameters(motion_weight=1, recovery_base=0, noise_sd=0)
        np.testing.assert_array_equal(four_state_kernel(Exposure(), params), np.eye(4))
        kernel = four_state_kernel(Exposure(motion=0.5), params)
        np.testing.assert_array_equal(kernel, np.eye(4)[[3, 3, 3, 3]])

    def test_all_resolutions_preserve_probability(self):
        for bins, observation in product(RESOLUTIONS, (GOOD, POOR)):
            with self.subTest(bins=bins, observation=observation):
                kernel = mixed_kernel(bins, observation)
                self.assertEqual(kernel.shape, (bins, bins))
                self.assertTrue(np.all(np.isfinite(kernel) & (kernel >= 0)))
                np.testing.assert_allclose(kernel.sum(axis=1), 1, atol=1e-12, rtol=0)

    def test_300_bin_sequence_matches_working_predictor(self):
        trace = [GOOD, POOR, MILD, POOR]
        expected = initial_distribution()
        actual, _ = simulate(300, trace)
        for index, observation in enumerate(trace, start=1):
            result = predict_next(expected, observation)
            expected = result["distribution"]
            np.testing.assert_allclose(
                actual[index, :3], result["state_probabilities"], atol=1e-12, rtol=0
            )
            self.assertAlmostEqual(actual[index, 3], result["mean_burden"], places=12)

    def test_fine_grid_not_lumpable_under_either_coarse_partition(self):
        centers, groups = centers_and_groups(600)
        coarse_destinations = mixed_kernel(600, MILD) @ np.eye(3)[groups]
        mild_to_high = coarse_destinations[groups == 1, 2]
        self.assertGreater(np.ptp(mild_to_high), 0.5)
        upper_mild_to_high = coarse_destinations[(groups == 1) & (centers >= 0.5), 2]
        self.assertGreater(np.ptp(upper_mild_to_high), 0.5)

    def test_network_coefficient_negative_control(self):
        for bins in RESOLUTIONS:
            with self.subTest(bins=bins):
                good, _ = simulate(bins, [GOOD] * 3, MOTION_ONLY_PARAMS)
                poor, _ = simulate(bins, [POOR] * 3, MOTION_ONLY_PARAMS)
                np.testing.assert_array_equal(good, poor)
