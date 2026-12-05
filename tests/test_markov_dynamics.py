
"""Tests for the Markov sickness model."""

import unittest

import numpy as np

from src.markov.dynamics import (
    DynamicsParameters,
    Exposure,
    deterministic_next,
    latent_step,
    lin_queue_step,
)

from src.markov.transitions import (
    classify_burden,
    transition_matrix,
)


class TestMarkovDynamics(unittest.TestCase):

    def test_original_lin_queue_algebra(self):

        result = lin_queue_step(
            0.4,
            0.2,
            0.1,
            1.0,
            0,
            0.5,
            0.1,
            2,
        )

        self.assertAlmostEqual(
            result,
            0.5,
        )

    def test_zero_noise_transitions_are_deterministic(self):

        params = DynamicsParameters(
            noise_sd=0
        )

        matrix = transition_matrix(
            Exposure(),
            params,
        )

        np.testing.assert_allclose(
            matrix.sum(axis=1),
            1,
        )

    def test_matrix_is_stochastic(self):

        params = DynamicsParameters()

        conditions = [
            Exposure(),
            Exposure(
                motion=1,
                optical_flow=1,
            ),
            Exposure(
                expiry=0.5,
                delay=0.8,
                motion=0.4,
            ),
        ]

        for exposure in conditions:

            matrix = transition_matrix(
                exposure,
                params,
            )

            self.assertEqual(
                matrix.shape,
                (3, 3),
            )

            self.assertTrue(
                np.all(matrix >= 0)
            )

            np.testing.assert_allclose(
                matrix.sum(axis=1),
                [1, 1, 1],
                atol=1e-12,
            )

    def test_matches_supervisor_illustrative_matrix(self):

        params = DynamicsParameters()

        good = transition_matrix(
            Exposure(),
            params,
        )

        poor = transition_matrix(
            Exposure(
                motion=1,
                optical_flow=1,
            ),
            params,
        )

        self.assertAlmostEqual(
            good[0, 0],
            0.962,
            delta=0.001,
        )

        self.assertAlmostEqual(
            poor[0, 0],
            0.672,
            delta=0.001,
        )

        self.assertGreater(
            poor[2, 2],
            good[2, 2],
        )

    def test_boundaries_and_reproducibility(self):

        params = DynamicsParameters(
            noise_sd=0
        )

        self.assertEqual(
            classify_burden(1 / 3),
            1,
        )

        self.assertEqual(
            classify_burden(2 / 3),
            2,
        )

        self.assertEqual(
            deterministic_next(
                0.02,
                Exposure(),
                params,
            ),
            0.0,
        )

        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)

        value_a = latent_step(
            0.5,
            Exposure(motion=1),
            DynamicsParameters(),
            rng_a,
        )

        value_b = latent_step(
            0.5,
            Exposure(motion=1),
            DynamicsParameters(),
            rng_b,
        )

        self.assertEqual(
            value_a,
            value_b,
        )

    def test_reject_invalid_inputs(self):

        with self.assertRaises(ValueError):
            Exposure(expiry=1.1)

        with self.assertRaises(ValueError):
            DynamicsParameters(
                noise_sd=-1
            )

        with self.assertRaises(ValueError):
            transition_matrix(
                Exposure(),
                DynamicsParameters(),
                dt=0,
            )


if __name__ == "__main__":
    unittest.main()
