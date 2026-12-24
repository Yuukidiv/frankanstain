"""FR3 forward kinematics and approximate collision checks for offline practice.

Coordinates are in metres and radians, with the base at the table origin.
There is no dynamics, contact response or real robot interface in this backend.
"""

import numpy as np


# Fixed parent-frame translations followed by roll and joint-local Z rotation.
# https://github.com/frankarobotics/franka_description/blob/main/robots/fr3/kinematics.yaml
OFFSETS = np.array([
    [0, 0, 0.333],
    [0, 0, 0],
    [0, -0.316, 0],
    [0.0825, 0, 0],
    [-0.0825, 0.384, 0],
    [0, 0, 0],
    [0.088, 0, 0],
])
ROLLS = np.array([0, -1, 1, 1, -1, 1, 1]) * (np.pi / 2)
FLANGE_Z = 0.107
TCP_Z = 0.1034
TCP_YAW = -np.pi / 4
HOME = np.array([0, -0.5, 0, -2.0, 0, 1.5, np.pi / 4])

# Use the same conservative ranges as the pinned Menagerie franka_fr3 model.
LIMITS = np.array([
    [-2.7437, 2.7437],
    [-1.7837, 1.7837],
    [-2.9007, 2.9007],
    [-3.0421, -0.1518],
    [-2.8065, 2.8065],
    [0.5445, 4.5169],
    [-3.0159, 3.0159],
])


def _rx(a):
    s, c = np.sin(a), np.cos(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rz(a):
    s, c = np.sin(a), np.cos(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


_TILTS = tuple(_rx(a) for a in ROLLS)
_TOOL = _rz(TCP_YAW)


def frames(q):
    """Return world (position, rotation) for joints 1–7, flange, then TCP.

    Frame origins 1 and 2 coincide, as do 5 and 6. Each rotation's columns
    are local X, Y, Z in world coordinates. The fingers slide along TCP Y.
    """
    q = np.asarray(q, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("Expected seven finite joint angles")
    p, r = np.zeros(3), np.eye(3)
    result = []
    for offset, tilt, angle in zip(OFFSETS, _TILTS, q):
        p = p + r @ offset
        r = r @ tilt @ _rz(angle)
        result.append((p, r))
    flange = p + FLANGE_Z * r[:, 2]
    result.append((flange, r.copy()))
    result.append((flange + TCP_Z * r[:, 2], r @ _TOOL))
    return result


# Sample each long segment with overlapping spheres. Compare non-neighbouring
# body groups only, since neighbouring bodies meet by construction. The radii
# approximate link thickness for the preview and do not model CAD clearances.
_SEGMENTS = (
    # start, end, samples, radius, body group
    (0, 1, 7, 0.067, 0),   # base column
    (1, 2, 8, 0.052, 1),   # upper arm
    (2, 3, 3, 0.052, 1),
    (3, 4, 10, 0.050, 2),  # forearm
    (4, 5, 3, 0.045, 3),   # wrist
    (5, 6, 4, 0.041, 3),
    (6, 7, 3, 0.038, 4),   # hand
    (8, 9, 5, 0.011, 4),   # fingers
    (10, 11, 5, 0.011, 4),
)


def _sphere_data():
    weights, radii, groups = [], [], []
    for a, b, count, radius, group in _SEGMENTS:
        rows = np.zeros((count, 12))
        rows[:, b] = np.linspace(0, 1, count)
        rows[:, a] = 1 - rows[:, b]
        weights.extend(rows)
        radii.extend([radius] * count)
        groups.extend([group] * count)
    groups, radii = np.array(groups), np.array(radii)
    i, j = np.where(groups[None, :] - groups[:, None] > 1)
    return np.array(weights), radii, i, j, (radii[i] + radii[j]) ** 2


_WEIGHTS, _RADII, _I, _J, _DIST2 = _sphere_data()


class Kinematics:
    """Ideal joint tracking, sharing the simulated arm's controller interface."""

    def __init__(self):
        self.home = HOME.copy()
        self.limits = LIMITS.copy()
        self.reset()

    @property
    def q(self):
        return self._q.copy()

    def reset(self):
        self._q = self.home.copy()
        self.width = 0.08

    def hold(self):
        """No residual velocity or queued motion in the kinematic backend."""

    def pose(self):
        return frames(self._q)[-1]

    def evaluate(self, q):
        """TCP position, rotation and 6x7 world Jacobian (linear, angular)."""
        chain = frames(q)
        p, r = chain[-1]
        axes = np.array([rotation[:, 2] for _, rotation in chain[:7]])
        arms = p - np.array([point for point, _ in chain[:7]])
        return p, r, np.vstack((np.cross(axes, arms).T, axes.T))

    def collision(self, q, width):
        """Reject invalid commands, approximate self-contact and table contact."""
        q = np.asarray(q, dtype=float)
        if (q.shape != (7,) or not np.isfinite(q).all()
                or not 0 <= width <= 0.08 or np.any(q < self.limits[:, 0])
                or np.any(q > self.limits[:, 1])):
            return True
        chain = frames(q)
        tcp, tool = chain[-1]
        z = tool[:, 2]
        half = (width * 0.5 + 0.008) * tool[:, 1]
        root, tip = tcp - 0.054 * z, tcp + 0.008 * z
        points = np.array([
            [0, 0, 0.070], *(chain[k][0] for k in (0, 2, 3, 4, 6, 7)),
            root, root + half, tip + half, root - half, tip - half,
        ])
        centers = _WEIGHTS @ points
        if np.any(centers[:, 2] <= _RADII):
            return True
        separation = centers[_I] - centers[_J]
        return bool(np.any(np.einsum("ij,ij->i", separation, separation) <= _DIST2))

    def advance(self, q_command, width_command, dt):
        """Apply an already rate-limited command, without integrating dynamics."""
        q = np.asarray(q_command, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all() or not np.isfinite(width_command):
            raise ValueError("Expected a finite arm and gripper command")
        self._q = np.clip(q, self.limits[:, 0], self.limits[:, 1])
        self.width = float(np.clip(width_command, 0, 0.08))
