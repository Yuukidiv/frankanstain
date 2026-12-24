"""Numerical tests for the dependency-light FR3 preview."""

import unittest

import numpy as np

from frankanstain.kinematics import Kinematics, frames


class KinematicsTests(unittest.TestCase):
    def setUp(self):
        self.arm = Kinematics()

    def test_reference_geometry(self):
        # All-zero joint angles are useful for checking the link lengths even
        # though J4 and J6 prevent commanding this pose on the FR3.
        chain = frames(np.zeros(7))
        np.testing.assert_allclose([p for p, _ in chain], [
            [0, 0, .333], [0, 0, .333], [0, 0, .649], [.0825, 0, .649],
            [0, 0, 1.033], [0, 0, 1.033], [.088, 0, 1.033],
            [.088, 0, .926], [.088, 0, .8226],
        ], atol=1e-12)
        p, r = self.arm.pose()
        np.testing.assert_allclose(p, [.386104346875, 0, .548925118327], atol=1e-10)
        np.testing.assert_allclose(r, np.diag([1, -1, -1]), atol=1e-12)
        self.assertFalse(self.arm.collision(self.arm.home, .08))
        self.assertFalse(self.arm.collision(self.arm.home, 0.0))

    def test_geometric_jacobian_matches_finite_differences(self):
        rng = np.random.default_rng(42)
        for q in rng.uniform(*self.arm.limits.T, size=(5, 7)):
            _, r, jac = self.arm.evaluate(q)
            self.assertEqual(jac.shape, (6, 7))
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(r), 1.0)
            eps = 1e-6
            for idx, step in enumerate(eps * np.eye(7)):
                p1, r1 = frames(q + step)[-1]
                p0, r0 = frames(q - step)[-1]
                velocity = (p1 - p0) / (2 * eps)
                angular = ((r1 - r0) / (2 * eps)) @ r.T
                omega = angular[[2, 0, 1], [1, 2, 0]]
                np.testing.assert_allclose(jac[:, idx], np.r_[velocity, omega], atol=1e-8)

    def test_contacts_and_reach_limits(self):
        table = [0, 1.3, 0, -1.5, 0, 2.5, .785]
        folded = [0, 0, 0, -3.0, 0, 1.5, .785]
        self.assertLess(frames(table)[-1][0][2], 0)
        self.assertTrue(self.arm.collision(table, .08))
        self.assertGreater(min(p[2] for p, _ in frames(folded)), .12)
        self.assertTrue(self.arm.collision(folded, .08))
        # A tilted fingertip reaches the table only when the jaws spread.
        low = [0, .92, 0, -1.5, 0, 2.5, -np.pi / 4]
        self.assertFalse(self.arm.collision(low, 0.0))
        self.assertTrue(self.arm.collision(low, .08))
        self.assertTrue(self.arm.collision(np.zeros(7), .04))
        self.assertTrue(self.arm.collision(self.arm.q, .09))
        self.assertTrue(self.arm.collision(np.full(7, np.nan), .04))

    def test_advance_hold_reset_and_state_isolation(self):
        q = self.arm.q
        q[0] = .25
        self.assertEqual(self.arm.q[0], 0.0)
        self.arm.evaluate(q)
        self.assertEqual(self.arm.q[0], 0.0)
        self.arm.advance(q, .035, .01)
        self.arm.hold()
        np.testing.assert_array_equal(self.arm.q, q)
        self.assertEqual(self.arm.width, .035)
        with self.assertRaises(ValueError):
            self.arm.advance(q, np.nan, .01)
        self.arm.reset()
        np.testing.assert_array_equal(self.arm.q, self.arm.home)
        self.assertEqual(self.arm.width, .08)


if __name__ == "__main__":
    unittest.main()
