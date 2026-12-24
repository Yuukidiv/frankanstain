"""Synthetic landmarks and a simulated arm. No webcam is opened."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from frankanstain.kinematics import Kinematics
from frankanstain.session import Session
from frankanstain.view import camera_status
from frankanstain.vision import CameraTiming, Observation, closed_fist


def fingers(curled):
    points = np.zeros((21,3))
    for i, x in enumerate((.034, .012, -.012, -.032)):
        base = 5+4*i
        points[base] = [x, .078, 0]
        if i in curled:
            points[base+1] = [x, .092, .030]
            points[base+2] = [x, .073, .045]
            points[base+3] = [x, .055, .029]
        else:
            points[base+1] = [x, .114, .003]
            points[base+2] = [x, .134, .004]
            points[base+3] = [x, .151, .010]
    points[4] = points[8]  # thumb and index touch in every case
    return points


class GestureTests(unittest.TestCase):
    def test_pinch_is_not_a_fist(self):
        for curled in ((), (0,), (0,1,2), (1,2,3)):
            self.assertFalse(closed_fist(fingers(curled)))
        self.assertFalse(closed_fist(np.zeros((21,3))))

    def test_fist_is_independent_of_camera_angle_scale_and_side(self):
        points = fingers(range(4))
        for scale in (.6, 1.4):
            for side in (-1, 1):
                rotated = points[:,[2,0,1]] * [scale, scale*side, scale] + [.3, .1, -.4]
                self.assertTrue(closed_fist(rotated))


class ResetTests(unittest.TestCase):
    def setUp(self):
        stub = patch("frankanstain.session.Camera")
        self.sample = stub.start().return_value.sample
        self.addCleanup(stub.stop)
        self.s = Session(Kinematics(), "camera")
        self.addCleanup(self.s.close)
        self.timing = CameraTiming()
        self.now = 0.
        self.palm = Observation(0., True, handedness="Right", width=.08,
                                position=np.array([0.,0.,-.5]))
        self.frames(3, x=0.)
        self.s.press(self.now)
        self.s.clutch.rotate = False
        for n in range(1,16):
            self.frames(1, x=.008*n, width=.04)
        self.assertTrue(self.s.clutch.active)
        self.assertGreater(np.linalg.norm(self.s.sim.q-self.s.sim.home), .01)

    def frames(self, count, fist=False, x=.12, width=.08, lost=False, skip=False):
        for _ in range(count):
            self.now = round(self.now+.05, 5)
            obs = replace(self.palm,timestamp=self.now-.03,position=np.array([x,0.,-.5]),
                          valid=not lost, reason="No hand" if lost else "",fist=fist,width=width)
            self.timing.publish(obs,self.now)
            self.sample.return_value = obs
            if not skip:
                self.s.step(self.now,.05)

    def stop(self, reason="Joint limit", fist=False):
        with patch.object(self.s.motion, "step", side_effect=ValueError(reason)):
            self.frames(1, fist=fist)
        self.assertFalse(self.s.clutch.active)
        self.assertEqual(self.s.clutch.reason,reason)

    def test_held_command_does_not_restart_or_repeat_reset(self):
        s = self.s
        self.stop()
        self.assertIn("pugno",camera_status(s)[1])
        s.hits = 4
        with patch.object(s.sim, "reset", wraps=s.sim.reset) as reset:
            self.frames(17, fist=True)
            self.assertAlmostEqual(s.fist_progress,.8)
            reset.assert_not_called()
            self.frames(30, fist=True)
            reset.assert_called_once()
            np.testing.assert_array_equal(s.sim.q,s.sim.home)
            self.assertAlmostEqual(s.sim.width,.08)
            self.assertEqual(len(s.history),0)
            self.assertFalse(s.clutch.rotate)
            self.assertEqual(s.hits,4)
            self.assertTrue(s.home_returned)
            self.frames(4)
            self.assertFalse(s.clutch.active)
            s.release()
            self.frames(3)
            self.assertFalse(s.clutch.active)
            s.press(self.now)
            self.assertTrue(s.clutch.active)

    def test_release_after_limit_does_not_lose_reset_option(self):
        s = self.s
        self.stop("Outside workspace")
        s.release()
        self.frames(23, fist=True)
        self.assertTrue(s.home_returned)
        s.press(self.now)
        self.assertFalse(s.clutch.active)
        s.release()
        self.frames(4)
        self.assertEqual(camera_status(s)[0],"Pronto")

    def test_open_lost_skipped_or_stale_frame_breaks_hold(self):
        self.stop("Orientation limit")
        for kind in ("open","lost","skipped","stale","blur"):
            self.frames(12, fist=True)
            if kind == "blur":
                self.s.focus_lost()
                self.frames(25, fist=True)
                self.s.focused = True
                self.frames(1)
            elif kind == "stale":
                self.now += .6
                self.s.step(self.now,.05)
            else:
                self.frames(1, lost=kind=="lost", skip=kind=="skipped")
            self.frames(11, fist=True)
            self.assertFalse(self.s.home_returned,kind)
            self.assertLess(self.s.fist_progress,.6)
            self.frames(1)

    def test_already_closed_hand_must_open_first(self):
        self.stop("Unreachable target",fist=True)
        self.frames(30, fist=True)
        self.assertEqual(self.s.fist_progress,0)
        self.frames(2)
        self.frames(24, fist=True)
        self.assertTrue(self.s.home_returned)

    def test_normal_control_and_tracking_loss_never_trigger_reset(self):
        with patch.object(self.s.sim,"reset",wraps=self.s.sim.reset) as reset:
            self.frames(24, fist=True, width=0.)
            self.assertTrue(self.s.clutch.active)
            self.frames(1,lost=True)
            self.frames(30, fist=True)
            reset.assert_not_called()

    def test_resume_without_reset_cancels_gesture(self):
        self.stop("Predicted contact")
        self.s.release()
        self.frames(5)
        self.s.press(self.now)
        self.frames(1)
        self.assertTrue(self.s.clutch.active)
        self.assertFalse(self.s.limit_reason)
        self.s.release()
        self.frames(26, fist=True)
        self.assertFalse(self.s.home_returned)
