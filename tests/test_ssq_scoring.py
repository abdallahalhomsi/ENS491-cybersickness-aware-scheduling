"""Unit tests for Kennedy SSQ scoring. Run: python -m unittest tests.test_ssq_scoring"""
import io
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.ssq_scoring import (  # noqa: E402
    SYMPTOMS, kennedy_ssq_scores, ssq_scores_legacy,
)


def questionnaire(**ratings):
    row = {item: "None" for item in SYMPTOMS}
    for item, value in ratings.items():
        row[item.replace("_", " ")] = value
    return pd.DataFrame([row])


class KennedyScoring(unittest.TestCase):
    def test_hand_computed_example(self):
        # General discomfort = Slight (1): N and O
        # Fatigue = Slight (1): O
        # Nausea = Moderate (2): N and D
        # Blurred vision = Severe (3): O and D
        frame = questionnaire(**{"General discomfort": "Slight", "Fatigue": "Slight",
                                 "Nausea": "Moderate", "Blurred vision": "Severe"})
        # N_raw = 1 + 2 = 3; O_raw = 1 + 1 + 3 = 5; D_raw = 2 + 3 = 5
        score = kennedy_ssq_scores(frame).iloc[0]
        self.assertEqual((score.nausea_raw, score.oculomotor_raw, score.disorientation_raw),
                         (3, 5, 5))
        self.assertAlmostEqual(score.ssq_nausea, 3 * 9.54)            # 28.62
        self.assertAlmostEqual(score.ssq_oculomotor, 5 * 7.58)        # 37.90
        self.assertAlmostEqual(score.ssq_disorientation, 5 * 13.92)   # 69.60
        self.assertAlmostEqual(score.ssq_total, 13 * 3.74)            # 48.62
        # Legacy: 1 + 1 + 2 + 3 = 7 -> 26.18
        self.assertAlmostEqual(ssq_scores_legacy(frame).iloc[0].ssq_total_legacy, 7 * 3.74)

    def test_all_none_is_zero(self):
        score = kennedy_ssq_scores(questionnaire()).iloc[0]
        self.assertEqual(score.ssq_total, 0)

    def test_maximum(self):
        frame = questionnaire(**{item: "Severe" for item in SYMPTOMS})
        score = kennedy_ssq_scores(frame).iloc[0]
        self.assertAlmostEqual(score.ssq_total, 3 * 21 * 3.74)        # 235.62
        self.assertAlmostEqual(score.ssq_nausea, 3 * 7 * 9.54)        # 200.34

    def test_none_read_as_nan_is_zero(self):
        text = "ID," + ",".join(SYMPTOMS) + "\nP," + ",".join(
            ["Slight"] + ["None"] * 15) + "\n"
        default = pd.read_csv(io.StringIO(text))  # pandas turns "None" into NaN
        literal = pd.read_csv(io.StringIO(text), keep_default_na=False)
        self.assertTrue(default[SYMPTOMS[1]].isna().all())
        pd.testing.assert_frame_equal(kennedy_ssq_scores(default), kennedy_ssq_scores(literal))
        # General discomfort counts in N and O: total = 2 * 3.74
        self.assertAlmostEqual(kennedy_ssq_scores(literal).iloc[0].ssq_total, 2 * 3.74)

    def test_unknown_rating_raises(self):
        with self.assertRaises(ValueError):
            kennedy_ssq_scores(questionnaire(Fatigue="Mild"))


if __name__ == "__main__":
    unittest.main()
