"""Reproduce the gap between a detected palm, initial calibration and motion."""
import unittest
from unittest.mock import patch
from dataclasses import replace

import numpy as np

from frankanstain.kinematics import Kinematics
from frankanstain.session import Session
from frankanstain.vision import Observation
from frankanstain.view import camera_status


class CameraControlTests(unittest.TestCase):
    def setUp(self):
        stub = patch("frankanstain.session.Camera")
        self.sample = stub.start().return_value.sample
        self.addCleanup(stub.stop)
        self.s = Session(Kinematics(), "camera")
        self.addCleanup(self.s.close)
        self.palm = Observation(0., True, handedness="Right", width=.08,
                                position=np.array([0.,0.,-.5]), valid_frames=3)

    def start_early(self):
        self.sample.return_value = replace(self.palm, valid=False, calibration=.75,
                                           reason="Hold still at 50 cm", valid_frames=0)
        self.s.step(0.,.03)
        self.s.press(0.)
        self.assertFalse(self.s.clutch.active)
        self.assertEqual(camera_status(self.s)[0],"Calibrazione")

    def test_press_while_calibrating_then_move(self):
        self.start_early()
        for i in range(1,4):
            self.sample.return_value = replace(self.palm, timestamp=i*.04, valid_frames=i)
            self.s.step(i*.04,.04)
            self.assertEqual(self.s.clutch.active, i==3)
        np.testing.assert_allclose(self.s.sim.q,self.s.sim.home,atol=1e-10)
        for i in range(4,36):
            displacement = min((i-3)*.008,.1)
            self.sample.return_value = replace(self.palm, timestamp=i*.04,
                                               position=np.array([displacement,0.,-.5]))
            self.s.step(i*.04,.04)
        self.assertGreater(self.s.sim.pose()[0][0]-self.s.motion.origin.p[0],.045)
        self.s.release()
        self.assertFalse(self.s.clutch.active)

    def test_fresh_camera_streak_even_if_dashboard_has_not_redrawn(self):
        self.sample.return_value = self.palm
        self.s.step(0.,.01)
        self.sample.return_value = replace(self.palm,timestamp=.18,valid_frames=8)
        self.s.press(.19)
        self.assertTrue(self.s.clutch.active)

    def test_mirrored_screen_axes_and_legacy_mapping(self):
        for mapping, palm_delta, expected in (
            ("mirror", [.1, 0, 0], [.05, 0, 0]),
            ("mirror", [0, .1, 0], [0, 0, .05]),
            ("mirror", [0, 0, .1], [0, -.05, 0]),
            ("table", [0, .1, 0], [0, .05, 0]),
            ("table", [0, 0, .1], [0, 0, .05]),
        ):
            with self.subTest(mapping=mapping, delta=palm_delta):
                s = Session(Kinematics(), "camera", camera_map=mapping)
                self.sample.return_value = self.palm
                s.press(0.)
                for i in range(1, 65):
                    move = np.array(palm_delta)*min(1.,i/40)
                    self.sample.return_value = replace(self.palm,timestamp=i*.025,
                                                       position=self.palm.position+move)
                    s.step(i*.025, .025)
                self.assertTrue(s.clutch.active, s.clutch.reason)
                np.testing.assert_allclose(s.sim.pose()[0]-s.motion.origin.p, expected, atol=.002)
                s.close()

    def test_invalid_press_reports_actual_reason(self):
        self.sample.return_value = Observation(0.,reason="No hand")
        self.s.press(0.)
        self.assertEqual(self.s.clutch.reason, "No hand")
        self.sample.return_value = replace(self.palm,timestamp=.04)
        self.s.step(.04,.04)
        self.assertFalse(self.s.clutch.active)
        self.assertIsNone(self.s.pending)

    def test_interruption_cancels_initial_press(self):
        for kind in ("lost","changed","stale","release","focus","calibrate","timeout"):
            with self.subTest(kind=kind):
                self.s.switch("camera")
                self.start_early()
                if kind=="release":
                    self.s.release()
                elif kind=="focus":
                    self.s.focus_lost()
                elif kind=="calibrate":
                    self.s.interrupt("Recalibrating")
                elif kind=="timeout":
                    for i in range(1,22):
                        self.sample.return_value = replace(self.sample.return_value,timestamp=i*.1)
                        self.s.step(.1*i,.1)
                else:
                    self.sample.return_value = {
                        "lost": Observation(.04,reason="No hand"),
                        "changed": replace(self.palm,timestamp=.04,handedness="Left"),
                        "stale": replace(self.palm,timestamp=-.4),
                    }[kind]
                    self.s.step(.04,.04)
                self.assertIsNone(self.s.pending)
                self.sample.return_value = replace(self.palm,timestamp=2.2)
                self.s.step(2.2,.03)
                self.assertFalse(self.s.clutch.active)
                self.s.release()
                self.s.press(2.2)
                self.assertTrue(self.s.clutch.active)
