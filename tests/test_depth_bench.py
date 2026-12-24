import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from frankanstain import depth_bench as bench
from frankanstain.vision import Observation


MARKS = [(1, 0.50), (3, 0.40), (5, 0.60)]


def observe(frame, timestamp):
    distance = 0.5 if timestamp < 2 else 0.4 if timestamp < 4 else 0.6
    return Observation(timestamp, valid=True, position=np.array([0, 0, -distance]),
                       palm_px=(5, 4), span_px=10)


class BenchTests(unittest.TestCase):
    def test_compare_displacements_even_with_metric_bias(self):
        tracker = Mock()
        tracker.process.side_effect = observe
        # A constant +0.3 m bias cancels in the first two windows, but the
        # third estimate moves in the wrong direction.
        predict = Mock(side_effect=lambda frame: np.full((10, 20), 0.8 if frame < 20 else 0.7))
        rows = bench.measure(range(60), 10, MARKS, tracker, predict)
        self.assertEqual(predict.call_count, 9)
        self.assertAlmostEqual(rows[1]["displacement_m"], -0.1)
        self.assertAlmostEqual(rows[4]["abs_error_m"], 0)
        self.assertAlmostEqual(rows[5]["abs_error_m"], 0.2)
        palm, metric = list(bench.summary(rows))
        self.assertIn("direction 2/2", palm)
        self.assertIn("direction 1/2", metric)

    def test_unmirrored_palm_only(self):
        depth = np.full((10, 20), 10.0)
        obs = observe(None, 1)
        depth[3:6, 4:7] = 0.5
        depth[4, 5] = np.nan
        self.assertEqual(bench.palm_depth(depth, obs), 0.5)
        depth[3:6, 4:7] = 0
        self.assertIsNone(bench.palm_depth(depth, obs))

    def test_missing_reference_does_not_shift_calibration(self):
        tracker = Mock()
        tracker.process.side_effect = lambda f, t: Observation(t) if t < 2 else observe(f, t)
        rows = bench.measure(range(40), 10, MARKS, tracker)
        self.assertAlmostEqual(rows[1]["estimate_m"], 0.40)
        self.assertIsNone(rows[1]["displacement_m"])
        self.assertEqual(rows[2]["frames"], 0)
        self.assertIn("measured 0/2", next(bench.summary(rows)))

    def test_validate_marks(self):
        self.assertEqual(bench.parse_marks(["1:0.5", "3:0.4", "5:0.6"]), MARKS)
        for tokens in (["1:1"], ["1:1", "2:nan"], ["1:0.5", "1.1:0.4"],
                       ["0:0.5", "3:0.4"], ["1:1", "2:1"], ["1:1", "2:0"]):
            with self.assertRaises(ValueError):
                bench.parse_marks(tokens)

    def test_csv_cli_without_camera_or_models(self):
        clip = Mock()
        clip.get.return_value = 10
        clip.read.side_effect = [(True, np.zeros((10, 12, 3)))] * 52 + [(False, None)]
        cv = Mock()
        cv.VideoCapture.return_value = clip
        with tempfile.TemporaryDirectory() as temp:
            video = Path(temp, "sample.mp4")
            video.touch()
            out = Path(temp, "result.csv")
            with patch.dict("sys.modules", cv2=cv), patch.object(bench, "HAND_MODEL", video), \
                    patch.object(bench, "Tracker") as tracker, patch("builtins.print"):
                tracker.return_value.process.side_effect = observe
                bench.main([str(video), "--marks", "1:0.5", "3:0.4", "5:0.6", "--out", str(out)])
            clip.release.assert_called_once()
            tracker.return_value.close.assert_called_once()
            cv.VideoCapture.assert_called_once_with(str(video.resolve()))
            with out.open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 3)
            self.assertAlmostEqual(float(rows[2]["displacement_m"]), 0.1)
