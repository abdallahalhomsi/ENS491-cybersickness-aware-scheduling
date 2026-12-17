"""Unit checks for the independent three-state RAN estimator."""

from dataclasses import FrozenInstanceError
from inspect import signature
import unittest

from discomfort_markov import predict_next
from empirical_markov import BASELINE, MATRICES
from ran_belief import DEFAULT_PRIOR, ThreeStateBeliefEstimator, WINDOW_SECONDS


class TestThreeStateBeliefEstimator(unittest.TestCase):
    def setUp(self):
        self.model = ThreeStateBeliefEstimator()
        self.model.initialize_user("a", timestamp_s=10)

    def test_start_and_read_without_update(self):
        state = self.model.get_estimate("a")
        self.assertEqual(state.probabilities, DEFAULT_PRIOR)
        self.assertEqual(state.risk, 0.0)
        self.assertTrue(state.stale)
        self.assertEqual(state.timestamp_s, 10)
        self.assertIsNone(state.last_telemetry_s)
        with self.assertRaises(FrozenInstanceError):
            state.timestamp_s = 11

    def test_actual_matrix_and_risk(self):
        state = self.model.update_user("a", timestamp_s=70, delay_ms=20, deadline_expiry_ratio=.02)
        self.assertEqual(state.regime, "good")
        self.assertEqual(state.probabilities, predict_next(DEFAULT_PRIOR, MATRICES["good"]))
        self.assertEqual(state.risk, state.probabilities[2])
        self.assertAlmostEqual(sum(state.probabilities), 1.0)
        self.assertFalse(state.stale)

    def test_reference_multiplication(self):
        model = ThreeStateBeliefEstimator()
        model.initialize_user("a", timestamp_s=0)
        state = model.update_user("a", timestamp_s=60, delay_ms=35, deadline_expiry_ratio=.03)
        expected = (.15921399217103505, .5818514316029822, .2589345762259828)
        for actual, target in zip(state.probabilities, expected):
            self.assertAlmostEqual(actual, target, places=12)

    def test_isolated_sessions_and_reuse(self):
        self.model.initialize_user("b", timestamp_s=0)
        self.model.update_user("a", timestamp_s=70, delay_ms=55, deadline_expiry_ratio=.10)
        self.assertEqual(self.model.get_estimate("b").probabilities, DEFAULT_PRIOR)
        self.model.remove_user("a")
        with self.assertRaises(KeyError):
            self.model.get_estimate("a")
        self.assertEqual(self.model.initialize_user("a", timestamp_s=80).probabilities, DEFAULT_PRIOR)

    def test_missing_baseline_then_resume_on_correct_time(self):
        one = self.model.update_user("a", timestamp_s=70, delay_ms=35, deadline_expiry_ratio=.03)
        two = self.model.update_user("a", timestamp_s=130, delay_ms=35)
        self.assertTrue(two.stale)
        self.assertEqual(two.regime, "baseline_missing")
        self.assertEqual(two.last_telemetry_s, 70)
        self.assertEqual(two.missing_windows, 1)
        self.assertEqual(two.probabilities, predict_next(one.probabilities, BASELINE))
        three = self.model.update_user("a", timestamp_s=190, delay_ms=15, deadline_expiry_ratio=.01)
        self.assertFalse(three.stale)
        self.assertEqual(three.missing_windows, 1)
        self.assertEqual(three.probabilities, predict_next(two.probabilities, MATRICES["good"]))

    def test_invalid_inputs_do_not_consume_window(self):
        initial = self.model.get_estimate("a")
        for delay, ratio in [(float("nan"), .1), (float("inf"), .1), (-1., None),
                             (10., 1.01), (None, -.1), (5., True)]:
            with self.subTest(delay=delay, ratio=ratio), self.assertRaises(ValueError):
                self.model.update_user("a", timestamp_s=70, delay_ms=delay, deadline_expiry_ratio=ratio)
        self.assertIs(initial, self.model.get_estimate("a"))

    def test_bad_boundaries_and_no_extra_steps(self):
        self.assertEqual(WINDOW_SECONDS, 60)
        for stamp in [10, 11, 69, 130, 70.0, True]:
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                self.model.update_user("a", timestamp_s=stamp)
        self.model.update_user("a", timestamp_s=70)
        with self.assertRaises(ValueError):
            self.model.update_user("a", timestamp_s=70)

    def test_future_telemetry_cannot_change_prefix(self):
        twin = ThreeStateBeliefEstimator()
        twin.initialize_user("x", timestamp_s=10)
        before = self.model.update_user("a", timestamp_s=70, delay_ms=35, deadline_expiry_ratio=.03)
        self.assertEqual(before, twin.update_user("x", timestamp_s=70, delay_ms=35, deadline_expiry_ratio=.03))
        a = self.model.update_user("a", timestamp_s=130, delay_ms=60, deadline_expiry_ratio=.09)
        b = twin.update_user("x", timestamp_s=130, delay_ms=15, deadline_expiry_ratio=.01)
        self.assertGreater(a.risk, b.risk)
        self.assertEqual(before.timestamp_s, 70)
        self.assertEqual(set(signature(self.model.update_user).parameters),
                         {"session_key", "timestamp_s", "delay_ms", "deadline_expiry_ratio"})

    def test_invalid_prior_and_session(self):
        for bad in [(.5, .5), (.1, .2, .3), (-.1, .3, .8), (float("nan"), 0, 1)]:
            with self.assertRaises(ValueError):
                ThreeStateBeliefEstimator(bad)
        with self.assertRaises(ValueError):
            self.model.initialize_user("a", timestamp_s=10)
        with self.assertRaises(ValueError):
            self.model.initialize_user("c", timestamp_s=-1)
        with self.assertRaises(KeyError):
            self.model.update_user("unknown", timestamp_s=60)


if __name__ == "__main__":
    unittest.main()
