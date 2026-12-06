import json
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.estimation import RANBeliefEstimator
from src.markov.dynamics import Exposure
from src.markov.interface import initial_distribution, transition_kernel
from src.markov.ran_prediction import (
    RANObservation,
    SCENARIO_PARAMS,
    predict_next,
)


class TestRANBelief(unittest.TestCase):
    def setUp(self):
        self.estimator = RANBeliefEstimator(delay_reference_ms=50)
        self.estimator.initialize_user("alice", timestamp_s=0)

    def update(self, timestamp_s, **overrides):
        inputs = {"delay_ms": 20, "deadline_expiry_ratio": 0.3}
        inputs.update(overrides)
        return self.estimator.update_user("alice", timestamp_s=timestamp_s, **inputs)

    def test_initial_belief_and_aggregation_boundaries(self):
        initial = self.estimator.get_estimate("alice")
        self.assertEqual((initial.comfortable, initial.mild, initial.high), (1, 0, 0))
        self.assertEqual(initial.timestamp_s, 0)
        np.testing.assert_array_equal(self.estimator.get_belief("alice"), initial_distribution())

        prior = np.zeros(300)
        prior[[0, 99, 100, 199, 200, 299]] = np.array([1, 2, 3, 4, 5, 1]) / 16
        estimator = RANBeliefEstimator(delay_reference_ms=50, initial_belief=prior)
        prior.fill(0)
        result = estimator.initialize_user("alice", timestamp_s=10)
        self.assertEqual(
            (result.comfortable, result.mild, result.high, result.risk),
            (3 / 16, 7 / 16, 6 / 16, 6 / 16),
        )

    def test_invalid_configuration(self):
        for prior in (
            np.ones(3) / 3,
            np.zeros(300),
            np.full(300, np.nan),
            np.r_[-0.1, 1.1, np.zeros(298)],
            initial_distribution() * 1.000001,
        ):
            with self.subTest(prior_shape=prior.shape), self.assertRaises(ValueError):
                RANBeliefEstimator(delay_reference_ms=50, initial_belief=prior)
        for reference in (0, -1, float("nan"), float("inf")):
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                RANBeliefEstimator(delay_reference_ms=reference)

    def test_repeated_updates_match_reference_and_preserve_probability(self):
        expected = initial_distribution()
        for second in range(1, 7):
            delay_ms, expiry = (65, 0.8) if second % 2 else (10, 0)
            reference = predict_next(
                expected, RANObservation(min(delay_ms / 50, 1), expiry)
            )
            expected = reference["distribution"]
            result = self.update(second, delay_ms=delay_ms, deadline_expiry_ratio=expiry)
            actual = self.estimator.get_belief("alice")
            np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
            self.assertTrue(np.all(actual >= 0))
            self.assertAlmostEqual(actual.sum(), 1.0, places=14)
            probabilities = (result.comfortable, result.mild, result.high)
            self.assertTrue(all(value >= 0 for value in probabilities))
            self.assertAlmostEqual(sum(probabilities), 1.0, places=14)
            self.assertEqual(result.risk, result.high)
            self.assertEqual(result.belief_timestamp_s, second)

    def test_configured_prior_and_risk_mapping(self):
        estimator = RANBeliefEstimator(
            delay_reference_ms=50,
            motion_levels=(0.8,),
            motion_weights=(1.0,),
            risk_mapping=lambda comfortable, mild, high: 0.5 * mild + high,
        )
        estimator.initialize_user("alice", timestamp_s=0)
        result = estimator.update_user(
            "alice", timestamp_s=1, delay_ms=20, deadline_expiry_ratio=0.3
        )
        kernel = transition_kernel(
            Exposure(motion=0.8, delay=0.4, expiry=0.3), SCENARIO_PARAMS
        )
        np.testing.assert_allclose(
            estimator.get_belief("alice"), initial_distribution() @ kernel,
            atol=1e-14, rtol=0,
        )
        self.assertAlmostEqual(result.risk, 0.5 * result.mild + result.high)

    def test_user_isolation_reset_and_removal(self):
        self.estimator.initialize_user("bob", timestamp_s=0)
        with self.assertRaises(ValueError):
            self.estimator.initialize_user("alice", timestamp_s=0)
        self.update(1)
        alice = self.estimator.get_belief("alice")
        self.assertGreater(np.count_nonzero(alice), 1)
        alice.fill(0)
        self.assertAlmostEqual(self.estimator.get_belief("alice").sum(), 1.0)
        np.testing.assert_array_equal(self.estimator.get_belief("bob"), initial_distribution())
        reset = self.estimator.reset_user("alice", timestamp_s=10)
        self.assertEqual(reset.timestamp_s, 10)
        self.assertFalse(reset.stale)
        np.testing.assert_array_equal(self.estimator.get_belief("alice"), initial_distribution())
        self.estimator.remove_user("bob")
        for method in (self.estimator.get_belief, self.estimator.get_estimate):
            with self.assertRaises(KeyError):
                method("bob")
        with self.assertRaises(KeyError):
            self.estimator.update_user("bob", timestamp_s=1)
        with self.assertRaises(KeyError):
            self.estimator.reset_user("bob", timestamp_s=10)

    def test_missing_telemetry_holds_belief_and_marks_stale(self):
        self.update(1)
        original = self.estimator.get_belief("alice")
        for second, field in ((2, "delay_ms"), (3, "deadline_expiry_ratio")):
            result = self.update(second, **{field: None})
            self.assertTrue(result.stale)
            self.assertEqual(result.timestamp_s, second)
            self.assertEqual(result.belief_timestamp_s, 1)
            np.testing.assert_array_equal(self.estimator.get_belief("alice"), original)
        replay = predict_next(original, RANObservation(0.4, 0.3))
        result = self.update(4)
        self.assertFalse(result.stale)
        self.assertEqual(result.belief_timestamp_s, 4)
        np.testing.assert_allclose(self.estimator.get_belief("alice"), replay["distribution"])

    def test_invalid_telemetry_does_not_consume_window(self):
        for field, value in (
            ("delay_ms", -0.1), ("delay_ms", float("inf")),
            ("deadline_expiry_ratio", 1.1), ("deadline_expiry_ratio", float("nan")),
            ("on_time_delivery_ratio", -0.1), ("on_time_delivery_ratio", "bad"),
        ):
            with self.subTest(field=field, value=value), self.assertRaises((TypeError, ValueError)):
                self.update(1, **{field: value})
        self.assertEqual(self.estimator.get_estimate("alice").timestamp_s, 0)
        self.assertEqual(self.update(1).timestamp_s, 1)

    def test_rejects_duplicate_old_and_skipped_windows(self):
        self.update(1)
        for second in (0, 1, 3, 2.0):
            with self.subTest(second=second), self.assertRaises(ValueError):
                self.update(second)
        self.assertEqual(self.estimator.get_estimate("alice").timestamp_s, 1)
        self.assertEqual(self.update(2).timestamp_s, 2)

    def test_telemetry_only_and_no_privileged_data_reads(self):
        self.estimator.initialize_user("bob", timestamp_s=0)
        with (
            patch("src.markov.dynamics.latent_step", side_effect=AssertionError("simulator")),
            patch("src.markov.questset_exposure.read_movement", side_effect=AssertionError("motion")),
            patch("pandas.read_csv", side_effect=AssertionError("dataset")),
        ):
            self.update(1, on_time_delivery_ratio=0.7)
            self.estimator.update_user(
                "bob", timestamp_s=1, delay_ms=20, deadline_expiry_ratio=0.3,
                on_time_delivery_ratio=0.1,
            )
        np.testing.assert_array_equal(
            self.estimator.get_belief("alice"), self.estimator.get_belief("bob")
        )
        for field in (
            "actual_motion", "acceleration", "rotation", "true_burden", "true_state",
            "participant_parameters", "future_delay_ms", "post_ssq", "transition_matrix",
        ):
            with self.subTest(field=field), self.assertRaises(TypeError):
                self.update(2, **{field: 0.5})

    def test_cold_start_without_offline_modules_or_project_data(self):
        script = textwrap.dedent("""
            import os
            import sys

            for name in (
                "src.markov.network_scenarios", "src.markov.simulate",
                "src.markov.questset_exposure", "src.markov.estimate_motion_prior",
                "src.markov.validate_motion_prior", "src.models.evaluate_svc_baseline",
                "pandas",
            ):
                sys.modules[name] = None

            project_data = [
                os.path.normcase(os.path.abspath(path)) + os.sep
                for path in ("data", "results")
            ]

            def guard(event, args):
                if event == "open" and isinstance(args[0], (str, bytes)):
                    path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
                    if any(path.startswith(directory) for directory in project_data):
                        raise AssertionError(f"Prediction tried to open {path}")

            sys.addaudithook(guard)
            from src.estimation import RANBeliefEstimator

            estimator = RANBeliefEstimator(delay_reference_ms=50.0)
            estimator.initialize_user("ran-session", timestamp_s=0)
            estimate = estimator.update_user(
                "ran-session", timestamp_s=1, delay_ms=20.0, deadline_expiry_ratio=0.3
            )
            assert estimate.belief_timestamp_s == 1 and not estimate.stale
        """)
        completed = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_kernel_receives_only_public_parameters_and_prior_motion(self):
        estimator = RANBeliefEstimator(
            delay_reference_ms=50, motion_levels=(0.2, 0.6), motion_weights=(0.3, 0.7)
        )
        estimator.initialize_user("session", timestamp_s=0)
        with patch("src.markov.interface.transition_kernel", wraps=transition_kernel) as kernel:
            estimator.update_user(
                "session", timestamp_s=1, delay_ms=20, deadline_expiry_ratio=0.3,
                on_time_delivery_ratio=0.7,
            )
        self.assertEqual(kernel.call_count, 2)
        for call, level in zip(kernel.call_args_list, (0.2, 0.6)):
            self.assertEqual(call.args[0], Exposure(
                motion=level, optical_flow=0.0, delay=0.4, expiry=0.3
            ))
            self.assertIs(call.args[1], SCENARIO_PARAMS)
            self.assertEqual(call.kwargs, {"dt": 1.0, "n_bins": 300})

    def test_different_future_windows_leave_shared_prefix_identical(self):
        self.estimator.initialize_user("bob", timestamp_s=0)
        for second in (1, 2):
            alice = self.update(second)
            bob = self.estimator.update_user(
                "bob", timestamp_s=second, delay_ms=20, deadline_expiry_ratio=0.3
            )
            self.assertEqual(alice, bob)
            np.testing.assert_array_equal(
                self.estimator.get_belief("alice"), self.estimator.get_belief("bob")
            )

        self.estimator.update_user(
            "bob", timestamp_s=3, delay_ms=50, deadline_expiry_ratio=1
        )
        self.assertEqual(self.estimator.get_estimate("alice"), alice)
        self.update(3, delay_ms=0, deadline_expiry_ratio=0)
        self.assertFalse(np.array_equal(
            self.estimator.get_belief("alice"), self.estimator.get_belief("bob")
        ))

    def test_cpp_parity_fixture(self):
        path = Path(__file__).parent / "fixtures" / "ran_belief.json"
        fixture = json.loads(path.read_text(encoding="utf-8"))
        indices = fixture["initial_bin_indices"]
        prior = np.zeros(fixture["n_bins"])
        prior[indices] = fixture["initial_bin_probabilities"]
        estimator = RANBeliefEstimator(
            delay_reference_ms=fixture["delay_reference_ms"],
            initial_belief=prior,
            motion_levels=fixture["motion_levels"],
            motion_weights=fixture["motion_weights"],
        )
        estimator.initialize_user("alice", timestamp_s=fixture["start_timestamp_s"])
        tolerance = fixture["absolute_tolerance"]
        for window in fixture["windows"]:
            result = estimator.update_user("alice", **window["input"])
            self.assertEqual(result.timestamp_s, window["input"]["timestamp_s"])
            np.testing.assert_allclose(
                (result.comfortable, result.mild, result.high),
                window["probabilities"], atol=tolerance, rtol=0,
            )
            self.assertAlmostEqual(result.risk, window["risk"], delta=tolerance)
            np.testing.assert_allclose(
                estimator.get_belief("alice")[indices],
                window["selected_bin_probabilities"], atol=tolerance, rtol=0,
            )
