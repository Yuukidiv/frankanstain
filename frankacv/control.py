"""World-frame, relative 6-DoF teleoperation and constrained differential IK."""
from dataclasses import dataclass
import math

import numpy as np
from .vision import NOMINAL_GAP

# The mirrored camera measures right, up, toward the lens. Looking at the
# robot from -Y, those directions are world +X, +Z and -Y respectively.
MIRROR_TO_WORLD = np.array([[1., 0., 0.],
                            [0., 0., -1.],
                            [0., 1., 0.]])


def norm(v):
    return float(np.linalg.norm(v))


def bounded(v, maximum):
    return v * min(1., maximum / max(1e-12, norm(v)))


def exp(v):
    """Rotation vector to SO(3), with angle in radians."""
    a = norm(v)
    if a < 1e-10:
        return np.eye(3)
    x, y, z = np.asarray(v) / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def log(r):
    """Principal rotation vector, including a stable branch close to 180 deg."""
    axis = np.array([r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1]]) / 2
    s = norm(axis)
    c = float(np.clip((np.trace(r)-1)/2, -1, 1))
    if c < 0 and s < 1e-6:
        v = np.linalg.eigh((r + r.T)/2)[1][:, -1]
        return v * math.atan2(s, c) * (-1 if axis @ v < 0 else 1)
    return axis if s < 1e-10 else axis * (math.atan2(s, c)/s)


@dataclass
class Pose:
    p: np.ndarray
    r: np.ndarray
    width: float

    @classmethod
    def read(cls, sim):
        return cls(*sim.pose(), sim.width)


class Motion:
    """Small position/rotation steps in world space with physical-backend feedback."""

    def __init__(self, sim):
        self.sim = sim
        self.origin = Pose.read(sim)
        self.lower = self.origin.p - [.145, .19, .23]
        self.upper = self.origin.p + [.16, .19, .14]
        self.hold()

    def hold(self):
        self.sim.hold()
        self.target = Pose.read(self.sim)
        self.q = self.sim.q
        self.v = np.zeros(7)
        self.width = self.target.width

    def request(self, target):
        if (not np.isfinite(target.p).all() or not np.isfinite(target.r).all()
                or not math.isfinite(target.width)
                or not np.allclose(target.r.T @ target.r, np.eye(3), atol=1e-5)
                or np.linalg.det(target.r) < 0):
            raise ValueError("Invalid pose")
        if np.any(target.p < self.lower) or np.any(target.p > self.upper):
            raise ValueError("Outside workspace")
        if norm(log(target.r @ self.origin.r.T)) > math.radians(65):
            raise ValueError("Orientation limit")
        self.target = Pose(target.p.copy(), target.r.copy(), float(np.clip(target.width, 0, .08)))

    def step(self, dt):
        """Integrate at <=10 ms even when GUI repaints are slow."""
        if not 0 < dt <= NOMINAL_GAP:
            raise ValueError("Stale control tick")
        count = math.ceil(dt / .010)
        for _ in range(count):
            self._integrate(dt / count)

    def _integrate(self, h):
        p, r, j = self.sim.evaluate(self.q)
        pos = self.target.p - p
        rot = log(self.target.r @ r.T)
        # Weight angular residuals as displacement at a 20 cm lever arm.
        j = j.copy()
        j[3:] *= .2
        twist = np.r_[bounded(pos * 13, .20), .2 * bounded(rot * 12, 1.15)]
        ji = np.linalg.solve(j @ j.T + .018**2 * np.eye(6), j).T
        posture = .18 * (self.sim.home - self.q)
        v = ji @ twist + (np.eye(7) - ji @ j) @ posture
        # Apply common scaling to preserve direction, then limit acceleration.
        v *= min(1., 1.45 / max(np.abs(v).max(), 1e-10))
        self.v += bounded(v - self.v, h * 9)
        next_q = self.q + self.v * h
        gap = self.width + float(np.clip(self.target.width - self.width, -.14*h, .14*h))
        lo, hi = self.sim.limits.T
        if np.any(next_q < lo + .018) or np.any(next_q > hi - .018):
            raise ValueError("Joint limit")
        if self.sim.collision(next_q, gap):
            raise ValueError("Predicted contact")
        if norm(self.v) < .003 and (norm(pos) > .008 or norm(rot) > .07):
            raise ValueError("Unreachable target")
        self.sim.advance(next_q, gap, h)
        self.q, self.width = next_q, gap
        if np.max(np.abs(self.sim.q - next_q)) > .25:
            raise ValueError("Tracking error")


class Clutch:
    """Every fault requires a release and a fresh press. No queued poses."""

    def __init__(self, motion, gain=(.5, .5, .5), rotational_gain=.85, *, mirror=False):
        self.motion = motion
        self.to_world = MIRROR_TO_WORLD if mirror else np.eye(3)
        self.gain = np.asarray(gain)
        self.rot_gain = rotational_gain
        self.rotate = True
        self.active = self.held = False
        self.reason = "Hold SPACE to move"
        self.last = None
        self.waiting = False

    def stop(self, reason):
        self.waiting = False
        self.active = False
        self.motion.hold()
        self.reason = reason

    def release(self):
        self.held = False
        self.stop("Hold SPACE to move")

    def press(self, obs, now):
        if self.held:
            return
        self.held = True
        self.motion.hold()
        reason = self.check(obs, now)
        if reason:
            self.stop(reason)
            return
        self.anchor = self.last = obs
        self.base = self.motion.target
        self.active = True
        self.grip_ready = abs(obs.width-self.base.width) < .005
        self.reason = "Tracking" if self.grip_ready else "Match your pinch to the current jaw opening"

    @staticmethod
    def check(obs, now):
        if obs is None:
            return "Waiting for input"
        if not obs.valid:
            return obs.reason or "Tracking lost"
        if not obs.fresh(now):
            return "Stale input"
        if not (np.isfinite(obs.position).all() and np.isfinite(obs.rotation).all()
                and np.isfinite(obs.width)):
            return "Invalid observation"
        return ""

    def update(self, obs, now, dt):
        if not self.active:
            return
        reason = self.check(obs, now)
        if reason:
            return self.stop(reason)
        try:
            if obs.handedness != self.anchor.handedness:
                raise ValueError("Hand changed")
            if not obs.follows(self.last):
                raise ValueError("Tracking interrupted")
            if not 0 < dt <= NOMINAL_GAP:
                raise ValueError("Stale control tick")
            # At low frame rates, wait at the measured pose instead of
            # extrapolating or latching a stop between two valid results.
            if obs.result_time is not None and now-obs.result_time > NOMINAL_GAP:
                if not self.waiting:
                    self.motion.hold()
                    self.waiting = True
                return
            self.waiting = False
            if obs.timestamp > self.last.timestamp:
                self._map(obs)
                self.last = obs
            self.motion.step(dt)
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.stop(str(exc))

    def _map(self, obs):
        old = self.motion.target
        elapsed = obs.timestamp - self.last.timestamp
        if (norm(obs.position - self.last.position) > .04 + elapsed * 1.7
                or norm(log(obs.rotation @ self.last.rotation.T)) > .35 + elapsed * 4):
            raise ValueError("Hand moved too fast")
        alpha = 1 - math.exp(-elapsed / .058)
        delta = self.gain * self.hand_delta(obs)
        dest = self.base.p + delta
        # A rotation vector changes basis just like a displacement. Keep the
        # tool's initial orientation and rotate around the mapped world axes.
        rel = self.to_world @ log(obs.rotation @ self.anchor.rotation.T) * self.rot_gain
        turn = exp(rel) @ self.base.r if self.rotate else self.base.r
        # Soft takeover. Re-engaging with different finger spacing must not drop
        # a held grip. Once the hand matches or crosses the current opening,
        # use absolute spacing so either endpoint can always be reached.
        if not self.grip_ready and (abs(obs.width-self.base.width)<.005 or
                (obs.width-self.base.width)*(self.last.width-self.base.width)<=0):
            self.grip_ready = True
            self.reason = "Tracking"
        gap = np.clip(obs.width, 0, .08) if self.grip_ready else self.base.width
        dp = dest - old.p
        dr = log(turn @ old.r.T)
        dw = gap - old.width
        self.motion.request(Pose(
            old.p + (alpha*dp if norm(dp) > .0015 else 0),
            exp(alpha*dr) @ old.r if norm(dr) > .017 else old.r,
            gap if abs(dw) <= .0008 and gap in (0., .08)
            else old.width + (alpha*dw if abs(dw) > .0008 else 0)))

    def hand_delta(self, obs):
        """Return palm displacement from this press in robot coordinates, before gain."""
        return self.to_world @ (obs.position - self.anchor.position)
