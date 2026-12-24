"""MJCF assembly checks and integration tests against the installed FR3."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from frankanstain.kinematics import Kinematics
from frankanstain.physics import Physics, _scene_xml


MODEL = Path(__file__).resolve().parents[1] / "assets" / "franka_fr3" / "fr3.xml"


class SceneTests(unittest.TestCase):
    def test_prepare_mjcf_without_mutating_source(self):
        # A tiny XML fixture tests mounting and path handling even on machines
        # without MuJoCo, meshes or a GL context. Hinge types are implicit.
        original = ET.fromstring("""
            <mujoco>
              <compiler meshdir="assets"/>
              <worldbody/>
              <keyframe><key qpos="0 0 0 0 0 0 0"/></keyframe>
              <actuator><motor joint="fr3_joint1"/></actuator>
            </mujoco>
        """)
        body = original.find("worldbody")
        for i in range(1, 8):
            body = ET.SubElement(body, "body", name=f"fr3_link{i}")
            ET.SubElement(body, "joint", name=f"fr3_joint{i}")
        ET.SubElement(body, "body", name="link8", pos="0 0 .107")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fr3.xml"
            source = ET.tostring(original)
            path.write_bytes(source)
            scene = ET.fromstring(_scene_xml(path))
            self.assertEqual(source, path.read_bytes())
            self.assertEqual(Path(scene.find("compiler").get("meshdir")), path.parent / "assets")
        self.assertIsNone(scene.find("keyframe"))
        arm_joints = scene.findall("worldbody//joint")
        self.assertEqual([x.get("name") for x in arm_joints],
                         [x.get("joint") for x in scene.findall("actuator/position")])
        self.assertEqual(len(arm_joints), 9)
        self.assertEqual([x.get("axis") for x in arm_joints[-2:]], ["0 1 0", "0 -1 0"])
        hand = scene.find(".//body[@name='fr3_link7']/body[@name='gripper']")
        self.assertEqual(hand.get("pos"), "0 0 0.107")
        self.assertEqual(hand.find("site[@name='tcp']").get("pos"), "0 0 0.1034")


@unittest.skipUnless(find_spec("mujoco") and MODEL.is_file(), "Requires MuJoCo and franka_fr3/fr3.xml")
class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm = Physics(str(MODEL))

    def setUp(self):
        self.arm.reset()

    def test_native_theme_only_changes_display_copy(self):
        from copy import copy
        from frankanstain.app import style_mesh

        model = self.arm.model
        original = model.geom_matid.copy()
        display = copy(model)
        style_mesh(display)
        self.assertTrue(np.any(display.geom_matid != original))
        self.assertLess(float(display.geom("table").rgba[0]), .03)
        self.assertGreater(float(display.geom("left_jaw_pad").rgba[1]), .95)
        np.testing.assert_array_equal(model.geom_matid, original)
        self.assertGreater(float(model.geom("table").rgba[0]), .1)

    def test_fk_jacobian_and_contacts_without_live_side_effects(self):
        arm = self.arm
        reference = Kinematics()
        for q in (arm.home, arm.home + np.linspace(-.15, .12, 7)):
            for measured, expected in zip(arm.evaluate(q), reference.evaluate(q)):
                np.testing.assert_allclose(measured, expected, atol=1e-5)
        self.assertFalse(arm.collision(arm.home, .08))
        self.assertFalse(arm.collision(arm.home, 0))
        self.assertTrue(arm.collision([0, 1.3, 0, -1.5, 0, 2.5, .785], .08))
        self.assertTrue(arm.collision(arm.home, .081))
        np.testing.assert_array_equal(arm.q, arm.home)
        self.assertEqual(arm.width, .08)
        self.assertEqual(arm.data.time, 0)

    def test_servo_motion_and_actual_pad_gap(self):
        arm = self.arm
        goal = arm.home + np.array([.08, .04, -.03, .04, .02, -.03, -.06])
        for i in range(100):
            t = min(1.0, i / 40)
            arm.advance(arm.home + t * (goal - arm.home), .08 - t * .05, .01)
        p, r = arm.pose()
        expected, expected_r, _ = arm.evaluate(goal)
        self.assertLess(np.linalg.norm(p - expected), .005)
        self.assertLess(np.linalg.norm(r - expected_r), .02)
        for width in (.03, 0, .08):
            arm.advance(goal, width, .3)
            left = arm.data.geom("left_jaw_pad").xpos
            right = arm.data.geom("right_jaw_pad").xpos
            self.assertAlmostEqual(np.linalg.norm(left - right) - .003, width, delta=.0005)
            self.assertAlmostEqual(arm.width, width, delta=.0005)

    def test_hold_reset_and_fractional_timestep(self):
        arm = self.arm
        for _ in range(60):
            arm.advance(arm.home, .03, 1 / 60)
        self.assertAlmostEqual(arm.data.time, 1.0, places=9)
        arm.advance(arm.home + .05, .08, .02)
        before = arm.q
        arm.hold()
        np.testing.assert_array_equal(arm.q, before)
        np.testing.assert_array_equal(arm.data.qvel, 0)
        np.testing.assert_array_equal(arm.data.ctrl, arm.data.qpos)
        with self.assertRaises(ValueError):
            arm.advance(arm.home, np.nan, .05)
        arm.reset()
        self.assertEqual(arm.width, .08)
        self.assertEqual(arm.data.time, 0)


if __name__ == "__main__":
    unittest.main()
