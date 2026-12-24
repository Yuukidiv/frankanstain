"""Synthetic, independent pinhole projections. No detector, network or camera required."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from frankanstain.vision import PalmEstimator, Tracker


SIZE = np.array([640, 480])
FRAME = (480, 640, 3)
FOCAL = 600


def rotation(rx=0, ry=0, rz=0):
    a, b, c = np.deg2rad([rx, ry, rz])
    ca, cb, cc = np.cos([a, b, c])
    sa, sb, sc = np.sin([a, b, c])
    return (np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
            @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
            @ np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]))


def sample(x=0.0, y=0.0, distance=0.5, rot=None, pinch=0.080, model_scale=1.0, side="Left"):
    # Palm dimensions and the tip separation are in metres. The weighted
    # centroid of the palm is at the origin before rotation and translation.
    points = np.zeros((21, 3))
    points[0] = [0, -0.048, 0]
    points[[5, 9, 13, 17], 0] = [0.035, 0.012, -0.012, -0.035]
    points[[5, 9, 13, 17], 1] = 0.032
    points[4] = [0.040, 0.065, 0.012]
    points[8] = [0.040 - pinch, 0.065, 0.012]
    if rot is not None:
        points = points @ rot.T
    normalized = 0.5 - FOCAL / SIZE * (points[:, :2] + [x, y]) / (distance - points[:, 2:])
    world = -points * model_scale + [0.02, 0.01, -0.01]
    return SimpleNamespace(
        hand_landmarks=[[SimpleNamespace(x=u, y=v, z=0.0) for u, v in normalized]],
        hand_world_landmarks=[[SimpleNamespace(x=u, y=v, z=w) for u, v, w in world]],
        handedness=[[SimpleNamespace(category_name=side, score=0.98)]],
    )


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.tracker = PalmEstimator(focal_px=FOCAL)

    def calibrate(self):
        for i in range(8):
            obs = self.tracker.observe(sample(), FRAME, i / 10)
            if i < 6:
                self.assertFalse(obs.valid)
        self.assertTrue(obs.valid, obs.reason)
        self.assertEqual(obs.handedness, "Left")
        self.assertAlmostEqual(obs.timestamp, 0.7)
        np.testing.assert_allclose(obs.position, [0, 0, -0.5], atol=1e-10)
        np.testing.assert_allclose(obs.rotation, np.eye(3), atol=1e-10)
        self.assertAlmostEqual(obs.span_px, 84.0)
        np.testing.assert_allclose(obs.palm_px, [320, 240])

    def test_depth_and_off_center_push(self):
        self.calibrate()
        for distance in (0.4, 0.5, 0.6):
            obs = self.tracker.observe(sample(0.06, 0.03, distance), FRAME, 1)
            self.assertTrue(obs.valid, obs.reason)
            np.testing.assert_allclose(obs.position, [0.06, 0.03, -distance], atol=1e-10)
            self.assertLess(obs.palm_px[0], SIZE[0] / 2)  # left in raw image

    def test_projected_hand_drives_arm_and_recovers_after_loss(self):
        from frankanstain.control import log, norm, exp
        from frankanstain.kinematics import Kinematics
        from frankanstain.session import Session

        with patch("frankanstain.session.Camera") as camera:
            s = Session(Kinematics(), "camera")
            source = camera.return_value.sample
            dt = 1/30
            for i in range(90):
                u = max(0., min(1., (i-30)/30))
                result = sample(.05*u, -.04*u, .5-.07*u, rotation(12*u,-11*u,18*u), .08*(1-u))
                source.return_value = self.tracker.observe(result, FRAME, i*dt)
                s.step(i*dt,dt)
                if i == 29:
                    s.press(i*dt)
            self.assertTrue(s.clutch.active, s.clutch.reason)
            p, r = s.sim.pose()
            np.testing.assert_allclose(p-s.motion.origin.p, [.025,-.035,-.02], atol=.002)
            basis = rotation(rx=90)
            expected = exp(.85*log(basis @ rotation(12,-11,18) @ basis.T)) @ s.motion.origin.r
            self.assertLess(norm(log(expected @ r.T)),.023)
            self.assertAlmostEqual(s.sim.width,0.,delta=.001)
            # A stalled frame, then restored tracking while space stays down.
            q = s.sim.q
            s.step(3.2,dt)
            self.assertFalse(s.clutch.active)
            for i in range(97,104):
                source.return_value = self.tracker.observe(sample(), FRAME, i*dt)
                s.step(i*dt,dt)
            np.testing.assert_equal(s.sim.q,q)
            self.assertFalse(s.clutch.active)
            s.release()
            s.press(103*dt)
            self.assertTrue(s.clutch.active)
            self.assertFalse(s.clutch.grip_ready)
            for i in range(104,144):
                source.return_value = self.tracker.observe(sample(pinch=0 if i<108 else .08),FRAME,i*dt)
                s.step(i*dt,dt)
            self.assertTrue(s.clutch.grip_ready)
            self.assertAlmostEqual(s.sim.width,.08,delta=.001)
            s.close()

    def test_tilt_compensation_and_unstable_world_scale(self):
        self.calibrate()
        for angles in [(36, 0, 0), (0, -30, 0), (0, 0, 70), (18, 30, -40)]:
            with self.subTest(angles=angles):
                rot = rotation(*angles)
                result = sample(0.04, -0.01, 0.45, rot, model_scale=1.25)
                obs = self.tracker.observe(result, FRAME, 1)
                self.assertTrue(obs.valid, obs.reason)
                self.assertAlmostEqual(np.linalg.det(obs.rotation), 1.0)
                np.testing.assert_allclose(obs.rotation, rot, atol=1e-10)
                np.testing.assert_allclose(obs.position, [0.04, -0.01, -0.45], atol=1e-10)

    def test_depth_under_small_landmark_noise(self):
        rng = np.random.default_rng(42)
        errors = []
        for i in range(150):
            distance = 0.5 if i < 30 else rng.uniform(0.4, 0.6)
            rot = None if i < 30 else rotation(*rng.uniform(-24, 24, 3))
            result = sample(distance=distance, rot=rot, model_scale=rng.uniform(0.85, 1.15))
            for px, pt in zip(result.hand_landmarks[0], result.hand_world_landmarks[0]):
                px.x, px.y = [px.x, px.y] + rng.normal(size=2) / SIZE
                pt.x, pt.y, pt.z = [pt.x, pt.y, pt.z] + rng.normal(size=3) * 0.0015
            obs = self.tracker.observe(result, FRAME, i / 30)
            if i >= 30:
                self.assertTrue(obs.valid, obs.reason)
                errors.append(abs(obs.position[2] + distance))
        self.assertLess(np.percentile(errors, 95), 0.02)

    def test_pinch_is_continuous_and_independent_of_pose(self):
        self.calibrate()
        for gap, expected in ((0.01, 0.0), (0.075 * 0.565, 0.04), (0.08, 0.08)):
            result = sample(rot=rotation(20, -25, 30), pinch=gap)
            obs = self.tracker.observe(result, FRAME, 1)
            self.assertTrue(obs.valid, obs.reason)
            self.assertAlmostEqual(obs.width, expected)
            np.testing.assert_allclose(obs.position, [0, 0, -0.5], atol=1e-10)

    def test_brief_label_noise_uses_live_pose_and_pinch(self):
        self.calibrate()
        for i in range(1, 5):
            rot = rotation(rz=3*i)
            result = sample(x=.01*i, rot=rot, pinch=.08-.017*i,
                            side="Left" if i < 3 else "Right")
            if i < 3:
                result.handedness[0][0].score = .56
            obs = self.tracker.observe(result, FRAME, .7+i*.05)
            self.assertTrue(obs.valid, obs.reason)
            self.assertEqual(obs.handedness, "Left")
            self.assertTrue(obs.label_stabilized)
            np.testing.assert_allclose(obs.position, [.01*i, 0., -.5], atol=1e-10)
            np.testing.assert_allclose(obs.rotation, rot, atol=1e-10)
        self.assertAlmostEqual(obs.width, 0.)
        obs = self.tracker.observe(sample(), FRAME, .95)
        self.assertTrue(obs.valid)
        self.assertFalse(obs.label_stabilized)

    def test_repeated_disagreement_cannot_extend_label_deadline(self):
        self.calibrate()
        for i in range(1, 7):
            obs = self.tracker.observe(sample(side="Right"), FRAME, .7+i*.048)
            self.assertEqual(obs.valid, i < 6)
        self.assertEqual(obs.reason, "Use calibrated hand or recalibrate")
        self.assertFalse(self.tracker.observe(sample(side="Right"), FRAME, 1.02).valid)
        self.assertTrue(self.tracker.observe(sample(), FRAME, 1.07).valid)

    def test_no_label_correction_during_calibration_or_after_lost_track(self):
        weak = sample()
        weak.handedness[0][0].score = .56
        self.assertFalse(self.tracker.observe(weak, FRAME, 0.).valid)
        self.calibrate()
        empty, two = sample(), sample()
        empty.hand_landmarks.clear()
        two.hand_landmarks *= 2
        for i, invalid in enumerate((empty, two)):
            t = .75 + i*.15
            self.assertFalse(self.tracker.observe(invalid, FRAME, t).valid)
            self.assertFalse(self.tracker.observe(weak, FRAME, t+.05).valid)
            self.assertTrue(self.tracker.observe(sample(), FRAME, t+.10).valid)
        self.assertFalse(self.tracker.observe(weak, FRAME, 1.2).valid)
        self.tracker.calibrate()
        self.assertFalse(self.tracker.observe(weak, FRAME, 1.25).valid)

    def test_mirrored_palm_and_jumps_cannot_inherit_uncertain_label(self):
        self.calibrate()
        for i, result in enumerate((sample(side="Right", x=.14),
                                    sample(side="Right", rot=rotation(rz=60)),
                                    sample(rot=rotation(ry=180)))):
            t = .75 + i*.1
            self.assertFalse(self.tracker.observe(result, FRAME, t).valid)
            self.assertTrue(self.tracker.observe(sample(), FRAME, t+.05).valid)

    def test_missing_ambiguous_clipped_and_degenerate_hands(self):
        self.calibrate()
        empty, two, clipped, invalid, inconsistent, incomplete, unclear = (sample() for _ in range(7))
        empty.hand_landmarks.clear()
        two.hand_landmarks *= 2
        clipped.hand_landmarks[0][4].x = 1.01
        invalid.hand_world_landmarks[0][5].z = np.nan
        inconsistent.hand_landmarks[0][9].x += 0.1
        incomplete.hand_world_landmarks[0].pop()
        unclear.handedness[0][0].score = 0.55
        for result in (empty, two, clipped, invalid, inconsistent, incomplete, unclear,
                       sample(rot=rotation(72)), sample(side="Right"), sample(distance=2.5)):
            obs = self.tracker.observe(result, FRAME, 1)
            self.assertFalse(obs.valid)
            self.assertTrue(obs.reason)
        self.assertTrue(self.tracker.observe(sample(), FRAME, 2).valid)

    def test_calibration_accepts_low_cadence_with_jitter(self):
        for timestamp in (0., .26, .49, .76, .98, 1.24):
            obs = self.tracker.observe(sample(), FRAME, timestamp)
        self.assertTrue(obs.valid, obs.reason)

    def test_calibration_rejects_motion_and_frame_gaps(self):
        for i in range(9):
            obs = self.tracker.observe(sample(x=i * 0.01), FRAME, i / 10)
            self.assertFalse(obs.valid)
        for i in range(10):
            obs = self.tracker.observe(sample(), FRAME, 2 + i * 0.4)
            self.assertFalse(obs.valid)
        self.tracker.calibrate()
        self.calibrate()
        self.assertFalse(self.tracker.observe(sample(), (720, 1280, 3), 1).valid)

    def test_one_noisy_frame_does_not_restart_calibration(self):
        for i in range(20):
            distance = .56 if i == 7 else .50
            obs = self.tracker.observe(sample(distance=distance),FRAME,i / 30)
        self.assertTrue(obs.valid,obs.reason)
        self.assertAlmostEqual(-obs.position[2],.5)

    def test_explicit_recalibration_allows_hand_change(self):
        self.calibrate()
        self.tracker.calibrate()
        for i in range(8):
            obs = self.tracker.observe(sample(side="Right"), FRAME, 1 + i / 10)
        self.assertTrue(obs.valid, obs.reason)
        self.assertEqual(obs.handedness, "Right")

    def test_bad_configuration(self):
        for invalid in [0, np.nan, -1, np.inf]:
            with self.assertRaises(ValueError):
                PalmEstimator(distance=invalid)
            with self.assertRaises(ValueError):
                PalmEstimator(focal_px=invalid)

    def test_detector_boundary_with_mocked_camera_libraries(self):
        cv, mp = MagicMock(), MagicMock()
        cv.flip.side_effect = lambda frame, axis: frame[:, ::-1].copy()
        def convert(frame, code):
            if code is cv.COLOR_BGR2GRAY:
                return frame.mean(axis=2).astype(np.uint8)
            if code is cv.COLOR_GRAY2BGR:
                return np.repeat(frame[:, :, None], 3, axis=2)
            self.assertIs(code, cv.COLOR_BGR2RGB)
            return frame[:, :, ::-1].copy()
        cv.cvtColor.side_effect = convert
        detector = mp.tasks.vision.HandLandmarker.create_from_options.return_value
        detector.detect_for_video.return_value = sample()
        frame = np.zeros(FRAME, dtype=np.uint8)
        frame[0, 0] = [1, 2, 3]
        with patch.dict("sys.modules", {"cv2": cv, "mediapipe": mp}):
            tracker = Tracker("dummy.task", focal_px=FOCAL)
            for i in range(8):
                obs = tracker.process(frame, i / 10)
            self.assertTrue(obs.valid)
            np.testing.assert_array_equal(mp.Image.call_args.kwargs["data"][0, 0], [3, 2, 1])
            np.testing.assert_array_equal(obs.image[0, -1], [2, 2, 2])
            self.assertEqual(detector.detect_for_video.call_args.args[1], 700)
            self.assertEqual(mp.tasks.vision.HandLandmarkerOptions.call_args.kwargs["num_hands"], 2)
            tracker.calibrate()
            self.assertFalse(tracker.process(frame, 0.8).valid)
            tracker.close()
            detector.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
