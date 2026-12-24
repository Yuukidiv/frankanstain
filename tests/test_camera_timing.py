"""Reproduce webcam cadence with a deterministic clock and no camera access."""

from contextlib import redirect_stdout
from io import StringIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from frankanstain.diagnostics import CameraReport
from frankanstain.kinematics import Kinematics
from frankanstain.session import Session
from frankanstain.view import camera_status
from frankanstain.vision import CameraTiming, Observation


class CameraTimingTests(unittest.TestCase):
    def setUp(self):
        mock = patch("frankanstain.session.Camera")
        self.camera = mock.start().return_value
        self.addCleanup(mock.stop)
        self.s = Session(Kinematics(), "camera")
        self.addCleanup(self.s.close)
        self.timing = CameraTiming()

    def publish(self, end, delay=.09, x=0., width=.08, error=""):
        obs = Observation(end-delay, not error, reason=error, handedness="Right",
                          width=width, position=np.array([x, 0., -.5]))
        self.timing.publish(obs, end)
        self.camera.sample.return_value = obs
        self.s.step(end, .02)
        return obs

    def engage(self):
        for i in range(3):
            self.publish(1.+i*.2, delay=.18)
        self.assertTrue(self.s.ready)
        self.s.press(1.4)
        self.assertTrue(self.s.clutch.active)

    def test_ten_hz_slow_processing_does_not_flicker_or_disengage(self):
        s = self.s
        origin = s.sim.pose()[0].copy()
        for i in range(140):
            now = 1.+i*.02
            if i % 5 == 0:
                self.publish(now, x=.08*np.clip((now-1.6)/1.2, 0., 1.))
            else:
                s.step(now, .02)
            if i == 10:
                self.assertEqual(camera_status(s)[0], "Pronto")
                s.press(now)
            if i >= 10:
                self.assertEqual(camera_status(s)[0], "Controllo attivo")
                self.assertFalse(s.clutch.waiting)
            self.assertFalse(s.input_error)
        self.assertAlmostEqual(s.input_hz, 10)
        self.assertAlmostEqual(s.lag_ms, 90)
        self.assertAlmostEqual(s.frame_age_ms, 170)
        self.assertAlmostEqual(s.sim.pose()[0][0]-origin[0], .04, delta=.005)

    def test_five_hz_holds_pose_and_jaws_then_accepts_next_result(self):
        self.engage()
        s = self.s
        self.publish(1.6, delay=.18, x=.05, width=.01)
        for i in range(1, 9):
            s.step(1.6+i*.02, .02)
        self.assertTrue(s.clutch.waiting)
        q, width = s.sim.q.copy(), s.sim.width
        s.step(1.78, .02)
        np.testing.assert_array_equal(s.sim.q, q)
        self.assertEqual(s.sim.width, width)
        self.assertTrue(s.clutch.active)
        self.publish(1.8, delay=.18, x=.06, width=.01)
        self.assertTrue(s.clutch.active)
        self.assertFalse(s.clutch.waiting)
        self.assertLess(s.sim.width, width)

    def test_real_stall_stops_and_needs_new_press_after_recovery(self):
        self.engage()
        s = self.s
        for i in range(1, 18):
            s.step(1.4+i*.02, .02)
        self.assertEqual(s.input_error, "Stale input")
        self.assertFalse(s.clutch.active)
        for i in range(3):
            obs = self.publish(1.76+i*.2, delay=.18)
            self.assertEqual(obs.valid_frames, i+1)
            self.assertFalse(s.clutch.active)
        s.release()
        s.press(2.16)
        self.assertTrue(s.clutch.active)

    def test_gap_between_polls_cannot_be_hidden_by_new_result(self):
        for i in range(3):
            obs = self.publish(1.+i*.04, delay=.025)
        self.assertAlmostEqual(obs.gap_limit, .15)
        self.s.press(1.08)
        self.s.step(1.20, .12)
        obs = self.publish(1.25, delay=.025)
        self.assertEqual(obs.valid_frames, 1)
        self.assertFalse(self.s.clutch.active)
        self.assertEqual(self.s.clutch.reason, "Tracking interrupted")

    def test_missing_hand_still_stops_immediately(self):
        self.engage()
        self.publish(1.6, delay=.18, error="No hand")
        self.assertEqual(self.s.clutch.reason, "No hand")
        self.assertFalse(self.s.clutch.active)
        for i in range(3):
            self.publish(1.8+i*.2, delay=.18)
        self.assertIn("Rilascia e premi ancora", camera_status(self.s)[1])
        self.assertFalse(self.s.clutch.active)
        self.s.interrupt("Outside workspace")
        self.assertIn("Limite di movimento", camera_status(self.s)[1])

    def test_overdue_result_cannot_start_a_new_window(self):
        self.engage()
        obs = self.publish(1.72, delay=.31)
        self.assertFalse(obs.valid)
        self.assertEqual(obs.valid_frames, 0)
        self.assertEqual(self.s.input_error, "Processing too slow")
        self.assertFalse(self.s.clutch.active)

    def test_timing_report_counts_results_once_and_excludes_pose_and_images(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            report = CameraReport(folder)
            for i in range(151):
                now = 1.+i*.1
                obs = self.publish(now, x=.013579)
                if i == 3:
                    self.s.press(now)
                if i == 13:
                    self.s.release()
                obs.label_stabilized = i in (5, 6)
                obs.image = np.zeros((2, 2, 3), dtype=np.uint8)
                report.update(self.s, now, .05)
                report.update(self.s, now+.05, .05)
            self.assertTrue(report.finished)
            report.close()
            path, = Path(folder).glob("webcam_*.txt")
            content = path.read_text(encoding="utf-8")
            self.assertIn("Risultati osservati: 151", content)
            self.assertIn("Etichette stabilizzate: 2", content)
            self.assertIn("Comando tenuto premuto (s): 1.00", content)
            self.assertIn("90.0 / 90.0 / 90.0", content)
            self.assertNotIn("Right", content)
            self.assertNotIn("013579", content)
            self.assertEqual(list(Path(folder).iterdir()), [path])
