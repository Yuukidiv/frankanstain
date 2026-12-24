import unittest
from unittest.mock import patch
from dataclasses import replace
import numpy as np

from frankanstain.control import Motion, Pose, Clutch, exp, log, norm
from frankanstain.kinematics import Kinematics
from frankanstain.session import Session, demo_obs, COURSE, INTERVAL


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.sim = Kinematics()
        self.motion = Motion(self.sim)
        self.clutch = Clutch(self.motion)
        self.start = demo_obs(0, 0)
        self.clutch.press(self.start, 0.)

    def test_exp_log(self):
        for v in ([0.,0.,0.], [1e-10,0.,0.], [.6,.3,-.08], [0.,np.pi,0.]):
            np.testing.assert_allclose(exp(log(exp(v))),exp(v),atol=1e-9)

    def test_workspace_rotation_and_limit_rejections(self):
        p = self.motion.origin
        for bad in (Pose(p.p+[0,0,.4],p.r,.08),
                    Pose(p.p,exp([1.3,0,0])@p.r,.08),
                    Pose(np.array([1,np.nan,0]),p.r,.08)):
            with self.assertRaises(ValueError):
                self.motion.request(bad)
        np.testing.assert_equal(self.sim.q, self.sim.home)

    def test_lost_stale_ambiguous_and_invalid_hand(self):
        for obs in (None, replace(self.start, valid=False, reason="Two hands"),
                    replace(self.start, handedness="Other"),
                    replace(self.start, timestamp=-2),
                    replace(self.start, width=float("nan"))):
            self.clutch.release()
            self.clutch.press(self.start, 0.)
            self.clutch.update(obs, .02, .02)
            self.assertFalse(self.clutch.active)
            self.clutch.press(self.start, .03)
            self.assertFalse(self.clutch.active)
            np.testing.assert_equal(self.sim.q, self.sim.home)

    def test_interrupt_and_rebase(self):
        close = replace(self.start, timestamp=.05, width=0, position=np.array([.07,0.,-.5]))
        self.clutch.update(close,.05,.05)
        self.assertLess(self.sim.width,.08)
        self.assertGreater(self.sim.pose()[0][0],self.motion.origin.p[0])
        self.clutch.release()
        q, gap = self.sim.q, self.sim.width
        rest = replace(self.start, timestamp=.3, position=np.array([-.1,0.,-.56]))
        self.clutch.update(rest,.3,.04)
        self.clutch.press(rest,.3)
        np.testing.assert_equal(self.sim.q,q)
        self.assertEqual(self.motion.target.width, gap)
        np.testing.assert_allclose(self.motion.target.p,self.sim.pose()[0])
        np.testing.assert_allclose(self.motion.target.r,self.sim.pose()[1])

    def test_predicted_contact_stops_motion(self):
        with patch.object(self.sim,"collision",return_value=True):
            self.clutch.update(replace(self.start,timestamp=.02),.02,.02)
        self.assertFalse(self.clutch.active)
        self.assertIn("contact",self.clutch.reason)
        np.testing.assert_equal(self.sim.q,self.sim.home)

    def test_three_axis_lock(self):
        self.clutch.rotate = False
        turn = replace(self.start, timestamp=.05, rotation=exp([.2,.1,.1]))
        self.clutch.update(turn,.05,.05)
        self.assertTrue(self.clutch.active)
        np.testing.assert_allclose(self.motion.target.r, self.motion.origin.r)

    def test_manual_and_focus(self):
        s = Session(self.sim,"manual")
        s.press(0)
        s.keys.update({"e","up","c"})
        for n in range(1,11):
            s.step(.025*n,.025)
        p = Pose.read(self.sim)
        self.assertGreater(p.p[2],s.motion.origin.p[2]+.008)
        self.assertLess(p.width,.075)
        self.assertGreater(log(p.r @ s.motion.origin.r.T)[0],.04)
        s.focus_lost()
        q = self.sim.q
        s.step(.35,.10)
        np.testing.assert_equal(self.sim.q,q)
        self.assertFalse(s.keys)
        self.assertFalse(s.clutch.active)

    def test_full_scripted_sequence(self):
        s = Session(self.sim)
        fps = 20
        for i, row in enumerate(COURSE):
            for _ in range(round(fps*INTERVAL)):
                s.step(0.,1/fps)
                self.assertTrue(s.clutch.active, s.clutch.reason)
            p = Pose.read(self.sim)
            base = s.motion.origin
            self.assertLess(norm(p.p-base.p-row[:3]/1000), .005, i)
            self.assertLess(norm(log(p.r @ (exp(np.deg2rad(row[3:6]))@base.r).T)), np.deg2rad(3), i)
            self.assertAlmostEqual(p.width,row[6]/1000,delta=.002)
        self.assertGreaterEqual(s.hits,5)


if __name__ == "__main__":
    unittest.main()
