import unittest

import numpy as np

from src.estimation import RANBeliefEstimator
from src.estimation.compare_representations import GOOD, POOR, mixed_kernel
from src.estimation.validate_comprehensive import (
    PATTERNS,
    bootstrap_indices,
    network_histories,
    session_scores,
    verify_production_replay,
)
from src.markov.interface import initial_distribution
from src.markov.ran_prediction import RANObservation, predict_next


class TestComprehensiveValidation(unittest.TestCase):
    def test_independent_history_design_is_reproducible(self):
        histories = network_histories()
        self.assertEqual(histories, network_histories())
        self.assertEqual(len(histories), 36)
        self.assertEqual(len({history.windows for history in histories}), 36)
        self.assertEqual({history.pattern for history in histories}, set(PATTERNS))
        self.assertGreater(len({len(history.windows) for history in histories}), 2)

    def test_bootstrap_keeps_session_rows_within_selected_history(self):
        histories = network_histories()
        indices = bootstrap_indices(histories, sessions=4, draws=10)
        np.testing.assert_array_equal(indices, bootstrap_indices(histories, sessions=4, draws=10))
        for draw in indices:
            np.testing.assert_array_equal(draw // 4, np.repeat(draw[:, :1] // 4, 4, axis=1))
            patterns = [histories[index // 4].pattern for index in draw[:, 0]]
            self.assertEqual([patterns.count(pattern) for pattern in PATTERNS], [6] * 6)

    def test_scores_average_within_sessions_and_keep_squared_error(self):
        forecast = np.array([[.5, .25, .25], [.5, .25, .25]]), np.array([.4, .4]), np.array([
            [.1, .7], [.1, .7],
        ])
        scores = session_scores(forecast, np.array([[.1, .4], [.7, 1.0]]))
        np.testing.assert_allclose(scores[:, 2], [.15, .45])
        np.testing.assert_allclose(scores[:, 3], [.045, .225])
        np.testing.assert_allclose(scores[:, 4], [.0625, .5625])
        np.testing.assert_array_equal(scores[:, 6], [1.0, .5])

    def test_cached_grid_matches_public_estimator_at_boundaries(self):
        trace = [GOOD, POOR, POOR, GOOD]
        prior = initial_distribution()
        expected = []
        for observation in trace:
            prior = prior @ mixed_kernel(300, observation)
            expected.append(prior / prior.sum())
        verify_production_replay(trace, expected)

    def test_completed_frame_cohort_and_no_due_frames(self):
        estimator = RANBeliefEstimator(delay_reference_ms=50)
        estimator.initialize_user("a", timestamp_s=0)
        # Ten known deadlines were due. Three expired and six arrived on time.
        estimator.update_user("a", timestamp_s=1, delay_ms=25,
                              deadline_expiry_ratio=3 / 10, on_time_delivery_ratio=6 / 10)
        valid = estimator.get_belief("a")
        reference = predict_next(initial_distribution(), RANObservation(.5, .3))
        np.testing.assert_array_equal(valid, reference["distribution"])
        # A closed window without due deadlines has no expiry denominator.
        stale = estimator.update_user("a", timestamp_s=2, delay_ms=None, deadline_expiry_ratio=None)
        self.assertTrue(stale.stale)
        self.assertEqual((stale.timestamp_s, stale.belief_timestamp_s), (2, 1))
        np.testing.assert_array_equal(estimator.get_belief("a"), valid)
