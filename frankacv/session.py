"""Inputs, repeatable demonstration, and simulator session. No GUI dependencies."""
from __future__ import annotations

import csv
from collections import deque
from pathlib import Path
import threading
import time
import numpy as np

from .control import Clutch, Motion, Pose, exp, log, norm
from .vision import CameraTiming, NOMINAL_GAP, Observation, Tracker

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "assets" / "franka_fr3" / "fr3.xml"
HAND = ROOT / "assets" / "hand_landmarker.task"
# Relative XYZ (mm), world rotation vector (degrees), gripper aperture (mm).
COURSE = np.array([
    [0, 0, 0, 0, 0, 0, 80],
    [0, 0, 50, 0, 0, 0, 80],
    [50, 0, 50, 0, 0, 0, 80],
    [50, 50, 0, 0, 0, 0, 80],
    [0, 50, 0, 0, 0, 0, 80],
    [0, 0, -75, 19, 0, 0, 45],
    [0, 0, -75, 0, -20, 0, 0],
    [65, -65, 20, 0, 0, 32, 0],
    [0, 0, 0, 0, 0, 0, 80],
], dtype=float)
STAGES = ("Home", "Lift", "Reach", "Traverse", "Return", "Roll", "Pitch & pinch",
          "Yaw & carry", "Release")
INTERVAL = 2.
DURATION = len(COURSE) * INTERVAL
FIST_HOLD = 1.0
LIMIT_STOPS = frozenset(("Joint limit", "Outside workspace", "Orientation limit",
                         "Unreachable target", "Predicted contact"))


def build_sim(backend):
    if backend == "auto" and MODEL.exists():
        # A partial model download should never break the offline demo.
        from fetch_assets import fetch
        try:
            fetch(only="fr3", offline=True)
        except (OSError, ValueError):
            print("FR3 assets incomplete. Starting the kinematic preview.")
            backend = "kinematic"
    if backend == "mujoco" or (backend == "auto" and MODEL.exists()):
        if not MODEL.exists():
            raise FileNotFoundError("Run setup.cmd to install the MuJoCo model")
        from .physics import Physics
        return Physics(str(MODEL))
    from .kinematics import Kinematics
    return Kinematics()


def demo_obs(t, now):
    # Synthetic palm input uses the exact same clutch, filter and IK as a webcam.
    i = min(len(COURSE)-1, int(t / INTERVAL))
    u = min(1., (t - i*INTERVAL)/1.08)
    u = u*u*(3-2*u)
    v = COURSE[max(i-1, 0)] * (1-u) + COURSE[i] * u
    return Observation(now, True, handedness="Synthetic",
                       position=v[:3]/500 - [0., 0., .5],
                       rotation=exp(np.deg2rad(v[3:6])/.85), width=v[6]/1000)


class Camera:
    """One capture slot and one observation slot. An invalid result latches a fault."""
    def __init__(self, index, distance, focal_px):
        self.index, self.distance, self.focal_px = index, distance, focal_px
        self.latest = Observation(0, reason="Starting camera")
        self.tracker = None
        self.done = threading.Event()
        self._new_frame = threading.Event()
        self.frame = None
        self.failure = ""
        self._lock = threading.Lock()
        self._fault = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _capture(self, cv):
        stream = cv.VideoCapture(self.index)
        try:
            if not stream.isOpened():
                raise RuntimeError(f"Cannot open camera {self.index}")
            stream.set(cv.CAP_PROP_FRAME_WIDTH, 640)
            stream.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
            stream.set(cv.CAP_PROP_FPS, 30)
            stream.set(cv.CAP_PROP_BUFFERSIZE, 1)
            while not self.done.is_set():
                ok, img = stream.read()
                if not ok:
                    raise RuntimeError("Camera disconnected")
                self.frame = (time.perf_counter(), img)
                self._new_frame.set()
        except Exception as exc:
            self.failure = str(exc)
            self.done.set()
        finally:
            stream.release()

    def _run(self):
        reader = None
        try:
            if not HAND.exists():
                raise RuntimeError("Run setup.cmd for webcam support")
            import cv2
            cv2.setNumThreads(1)
            self.tracker = Tracker(str(HAND), self.distance, self.focal_px)
            reader = threading.Thread(target=self._capture, args=(cv2,), daemon=True)
            reader.start()
            last = -1
            timing = CameraTiming()
            while not self.done.is_set():
                self._new_frame.wait(.05)
                self._new_frame.clear()
                frame = self.frame
                if frame is None or frame[0] == last:
                    continue
                last, img = frame
                obs = self.tracker.process(img, last)
                # Downsample the preview once per input, never once per GUI tick.
                if obs.image is not None:
                    h, w = obs.image.shape[:2]
                    scale = min(300/w, 174/h, 1.)
                    if scale < 1:
                        obs.image = cv2.resize(obs.image, (round(w*scale),round(h*scale)))
                timing.publish(obs, time.perf_counter())
                with self._lock:
                    self.latest = obs
                    if not obs.valid:
                        self._fault = obs
        except Exception as exc:
            self.failure = str(exc)
        finally:
            self.done.set()
            if reader is not None:
                reader.join(timeout=1)
            if self.tracker is not None:
                self.tracker.close()

    def sample(self):
        if self.failure:
            return Observation(0, reason=self.failure)
        with self._lock:
            obs = self._fault or self.latest
            self._fault = None
            return obs

    def calibrate(self):
        if self.tracker:
            self.tracker.calibrate()
        with self._lock:
            self.latest = Observation(0, reason="Recalibrating")
            self._fault = self.latest

    def close(self):
        self.done.set()
        self._new_frame.set()
        self._thread.join(timeout=2)


class Session:
    def __init__(self, sim, mode="demo", camera=0, distance=.5, focal_px=None,
                 gain=(.5, .5, .5), rotational_gain=.85, camera_map="mirror"):
        if camera_map not in ("mirror", "table"):
            raise ValueError("Unknown camera mapping")
        self.camera_map = camera_map
        self.focused = True
        self.sim, self.camera_options = sim, (camera, distance, focal_px)
        self.backend = "MuJoCo" if hasattr(sim, "model") else "Kinematics"
        self.camera = None
        self.keys = set()
        self.history = deque(maxlen=150)
        self.gains = (gain, rotational_gain)
        self.clock = 0.
        self.switch(mode)

    def switch(self, mode):
        if mode != "camera" and self.camera is not None:
            self.camera.close()
            self.camera = None
        if mode == "camera" and self.camera is None:
            self.camera = Camera(*self.camera_options)
        self.keys.clear()
        self.mode = mode
        self._reset_pose()
        self._cancel_gesture()
        self.manual = demo_obs(0., 0.)
        self.manual.handedness = "Keyboard"
        self.obs = None
        self.input_error = ""
        self.elapsed = 0.
        self.paused = False
        self.hits = 0
        self.samples = deque(maxlen=30)
        self.last_frame = -1
        self.input_hz = self.lag_ms = 0.
        self.frame_age_ms = 0.
        if mode == "demo":
            self.obs = demo_obs(0., 0.)
            self.clutch.press(self.obs, 0.)

    def _reset_pose(self):
        self.sim.reset()
        self.motion = Motion(self.sim)
        self.clutch = Clutch(self.motion, *(() if self.mode == "demo" else self.gains),
                             mirror=self.mode == "camera" and self.camera_map == "mirror")
        self.history.clear()
        self.pending = None
        self.ready = False
        self.dwell = 0.

    def _cancel_gesture(self):
        self.limit_reason = ""
        self.home_returned = False
        self.need_open = False
        self._clear_hold()

    def _clear_hold(self):
        self.fist_progress = 0.
        self._fist_start = None
        self._previous_fist = None

    def _check_home_gesture(self, dt):
        """A limit stays eligible on Space release. Only a fresh fist can reset."""
        obs = self.obs
        if self.home_returned:
            if self.clutch.held or obs.fist or not self.ready:
                self.ready = False
                return
            self.home_returned = False
        if not self.focused:
            return
        if self.clutch.active:
            if self.limit_reason:
                self._cancel_gesture()
            return
        if not self.limit_reason and self.clutch.reason in LIMIT_STOPS:
            self.limit_reason = self.clutch.reason
            self.need_open = obs.fist
        if not self.limit_reason:
            return
        if self.input_error or self.pending or not 0 < dt <= NOMINAL_GAP:
            self._clear_hold()
            return
        if not obs.fist:
            self.need_open = False
            self._clear_hold()
            return
        if self.need_open:
            return
        prev = self._previous_fist
        if (prev is None or obs.handedness != prev.handedness or not obs.follows(prev)
                or obs.fist_since != prev.fist_since):
            self._fist_start = obs.timestamp
        self._previous_fist = obs
        self.fist_progress = (obs.timestamp - self._fist_start) / FIST_HOLD
        if self.fist_progress < 1:
            return
        # Reset the simulator once. Keep the camera, calibration, view, course
        # score and orientation setting. Never re-engage on a held key.
        held, rotate = self.clutch.held, self.clutch.rotate
        self._reset_pose()
        self.clutch.held, self.clutch.rotate = held, rotate
        self.clutch.reason = "Home restored"
        self._cancel_gesture()
        self.home_returned = True

    @property
    def goal(self):
        return self.motion.origin.p + COURSE[self.hits % 5, :3] / 1000

    def input(self, now, dt):
        if self.mode == "camera":
            return self.camera.sample()
        if self.mode == "demo":
            return demo_obs(self.elapsed, self.elapsed)
        def pair(a, b):
            return int(a in self.keys) - int(b in self.keys)
        hand = self.manual
        if self.clutch.active:
            hand.position += dt * .23 * np.array([pair("d","a"), pair("w","s"), pair("e","q")])
            spin = [pair("up","down"), pair("right","left"), pair("x","z")]
            if self.clutch.rotate:
                hand.rotation = exp(dt*.9*np.array(spin)) @ hand.rotation
            hand.width = float(np.clip(hand.width + dt*.105*pair("v","c"), 0, .08))
        return Observation(now, True, handedness="Keyboard", position=hand.position.copy(),
                           rotation=hand.rotation.copy(), width=hand.width)

    def press(self, now):
        if self.mode == "demo":
            if not self.clutch.active:
                self.switch("demo")
            else:
                self.paused = not self.paused
            return
        if self.mode == "manual":
            self.manual.width = self.sim.width
        if self.clutch.held:
            return
        obs = self.input(now, 0.)
        if self.mode == "camera" and (self.home_returned or
                                      (self.limit_reason and obs and obs.fist)):
            self.clutch.held = True
            return
        if obs is not None and obs.result_time is not None:
            # A result can be published between the GUI clock read and sample().
            now = max(now, obs.result_time)
        if self.mode == "camera" and not self._ready(obs, now):
            # A press during initial calibration can finish on the same visible
            # hand. A missing, ambiguous or stale hand must never arm the robot.
            if self._visible(obs, now):
                self.pending = (now, obs)
                self.clutch.held = True
                self.clutch.stop("Wait for stable tracking")
                return
        self.clutch.press(obs, now)

    def _ready(self, obs, now):
        if self.clutch.check(obs, now):
            return False
        if obs.valid_frames is not None:
            return obs.valid_frames >= 3
        return len(self.samples) >= 3 and now-self.samples[-1] <= NOMINAL_GAP

    @staticmethod
    def _visible(obs, now):
        return (obs is not None and obs.fresh(now)
                and bool(obs.handedness) and (obs.valid or obs.calibration is not None))

    def _finish_press(self, now, dt):
        start, previous = self.pending
        obs = self.obs
        if (not self.clutch.held or not self._visible(obs, now) or obs.handedness != previous.handedness
                or not obs.follows(previous) or dt > NOMINAL_GAP or now-start > 2.):
            self.pending = None
            self.clutch.stop(self.input_error or "Tracking interrupted")
        elif self.ready:
            self.pending = None
            self.clutch.release()
            self.clutch.press(obs, now)
        else:
            self.pending = (start, obs)

    def interrupt(self, reason):
        self.pending = None
        self._cancel_gesture()
        self.clutch.stop(reason)

    def release(self):
        if self.mode != "demo":
            self.pending = None
            self.clutch.release()

    def focus_lost(self):
        self.keys.clear()
        self.focused = False
        self._clear_hold()
        if self.limit_reason:
            self.need_open = True
        if self.mode == "demo":
            self.paused = True
        else:
            self.release()

    def step(self, now, dt):
        if self.mode == "demo":
            if self.paused or not self.clutch.active:
                return
            if self.elapsed >= DURATION - 1e-8:
                self.switch("demo")
            self.elapsed = min(DURATION, self.elapsed + dt)
            now = self.elapsed
        self.clock += dt
        self.obs = self.input(now, dt)
        stamp = self.obs.timestamp
        if self.obs.result_time is not None:
            now = max(now, self.obs.result_time)
        self.input_error = self.clutch.check(self.obs, now)
        if self.input_error:
            self.samples.clear()
            self.input_hz = 0.
        elif self.last_frame != stamp:
            self.samples.append(stamp)
            if len(self.samples) > 1:
                self.input_hz = (len(self.samples)-1) / max(stamp-self.samples[0], .001)
            self.lag_ms = max(0., 1000*(now-stamp))
        if self.obs.result_time is not None:
            self.input_hz = self.obs.result_hz if self.obs.fresh(now) else 0.
            self.lag_ms = max(0., 1000*(self.obs.result_time-stamp))
            self.frame_age_ms = max(0., 1000*(now-stamp))
        self.last_frame = stamp
        if self.mode == "camera":
            self.ready = self._ready(self.obs, now)
            if self.pending is not None:
                self._finish_press(now, dt)
        self.clutch.update(self.obs, now, dt)
        if self.mode == "camera":
            self._check_home_gesture(dt)
        actual = Pose.read(self.sim)
        if self.clutch.active and not self.clutch.waiting:
            self.history.append((self.motion.target.p, actual.p))
            if norm(actual.p - self.goal) <= .015:
                self.dwell += dt
                if self.dwell >= .5 and self.hits < 10:
                    self.hits += 1
                    self.dwell = 0.
            else:
                self.dwell = 0.
        else:
            self.dwell = 0.

    def close(self):
        if self.camera:
            self.camera.close()
        self.sim.hold()


class Log:
    """Pose telemetry, timing and controller status. No webcam images."""
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.stream = open(path, "x", newline="", encoding="utf-8")
        self.writer = csv.writer(self.stream)
        columns = ["time_s", "mode", "active", "input_s", "input_hz", "latency_ms", "hits"]
        for name in ("target", "actual"):
            columns += [f"{name}_{a}" for a in ("x_m","y_m","z_m","rx_rad","ry_rad","rz_rad","gap_m")]
        self.writer.writerow(columns + ["frame_age_ms", "gap_limit_ms", "input_status", "controller_status"])

    def write(self, s):
        row = [s.clock, s.mode, int(s.clutch.active), s.last_frame, s.input_hz, s.lag_ms, s.hits]
        for pose in (s.motion.target, Pose.read(s.sim)):
            row.extend([*pose.p, *log(pose.r @ s.motion.origin.r.T), pose.width])
        self.writer.writerow(row + [s.frame_age_ms, 1000*s.obs.gap_limit if s.obs else 0,
                                    s.input_error or "OK", s.clutch.reason])

    def close(self):
        self.stream.close()
