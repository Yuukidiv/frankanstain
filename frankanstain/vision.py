"""RGB hand tracking with a calibrated palm scale. Only the live tracker needs OpenCV and MediaPipe."""

from dataclasses import dataclass, field
from collections import deque
from threading import Event

import numpy as np

NOMINAL_GAP = .150
MAX_RESULT_GAP = .400
MAX_PROCESSING = .300
MAX_FRAME_AGE = .500
MAX_CALIBRATION_GAP = .320  # Allow jitter around 4 Hz during the initial hold.
MAX_LABEL_GAP = .250  # Only bridge brief classifier changes on a continuous palm.


@dataclass
class Observation:
    """Mirrored right, up, toward camera. A hand 50 cm away has z = -0.5 m.

    Compare orientations as current.rotation @ reference.rotation.T.
    Never consume position, rotation or width when valid is False.
    """

    timestamp: float
    valid: bool = False
    reason: str = ""
    handedness: str = ""
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    width: float = 0.0
    image: np.ndarray | None = None
    palm_px: tuple[float, float] = (0.0, 0.0)  # original, unmirrored frame
    span_px: float = 0.0
    calibration: float | None = None  # valid palm, still collecting reference samples
    valid_frames: int | None = None  # counted by the capture worker, not by the renderer
    result_time: float | None = None  # same monotonic clock as timestamp
    gap_limit: float = NOMINAL_GAP
    result_hz: float = 0.
    label_stabilized: bool = False
    fist: bool = False
    fist_since: float | None = None

    def fresh(self, now):
        """Bound both capture age and silence after inference completed."""
        if self.result_time is None:
            return 0 <= now-self.timestamp <= NOMINAL_GAP
        return (0 <= self.result_time-self.timestamp <= MAX_PROCESSING
                and 0 <= now-self.timestamp <= MAX_FRAME_AGE
                and 0 <= now-self.result_time <= self.gap_limit)

    def follows(self, previous):
        """Never extend an expired result's deadline on arrival of a slow frame."""
        if self.timestamp < previous.timestamp:
            return False
        if self.result_time is None or previous.result_time is None:
            return self.timestamp-previous.timestamp <= NOMINAL_GAP
        return (self.result_time >= previous.result_time and
                previous.fresh(self.result_time) and
                self.timestamp-previous.timestamp <= MAX_RESULT_GAP)


class CameraTiming:
    """Measure actual output cadence independently of the GUI and camera FPS request."""
    def __init__(self):
        self.periods = deque(maxlen=16)
        self.previous = None
        self.streak = 0

    def publish(self, obs, finished):
        prev = self.previous
        obs.result_time = finished
        if prev is not None:
            period = finished-prev.result_time
            if 0 < period <= MAX_RESULT_GAP:
                self.periods.append(period)
            else:
                self.periods.clear()
        if self.periods:
            # A high percentile tolerates the occasional skipped frame. The
            # interval and the absolute sample age are both bounded.
            periods = sorted(self.periods)
            typical = periods[int(.80*(len(periods)-1))]
            obs.gap_limit = min(MAX_RESULT_GAP, max(NOMINAL_GAP, 2.5*typical))
            obs.result_hz = len(periods)/sum(periods)
        else:
            obs.gap_limit = MAX_RESULT_GAP
        if prev is None or prev.handedness != obs.handedness or not obs.follows(prev):
            self.streak = 0
        if not obs.fresh(finished):
            obs.valid, obs.reason, obs.calibration = False, "Processing too slow", None
        self.streak = self.streak+1 if obs.valid else 0
        obs.valid_frames = self.streak
        # Count on the worker so a missed open-hand frame breaks a hold even
        # when the display polls more slowly than the detector.
        if obs.valid and obs.fist:
            obs.fist_since = (prev.fist_since if self.streak > 1 and prev.fist
                              else obs.timestamp)
        self.previous = obs


_PALM = [0, 5, 9, 13, 17]  # wrist, index through little finger bases
_WEIGHTS = np.array([0.4, 0.15, 0.15, 0.15, 0.15])
_CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
           (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (17, 0))


def closed_fist(world):
    """Four curled fingers in 3D. A thumb/index pinch alone never qualifies."""
    wrist = world[0]
    bases = world[5:21:4]
    knuckles = world[6:21:4]
    tips = world[8:21:4]
    # A bent finger folds back toward the palm. Measure in hand space, so
    # turning the wrist or changing the apparent size cannot imitate a fist.
    proximal, distal = knuckles - bases, tips - knuckles
    lengths = np.linalg.norm(proximal, axis=1) * np.linalg.norm(distal, axis=1)
    if np.any(lengths < 1e-6):
        return False
    bend = np.sum(proximal * distal, axis=1) / lengths
    tucked = np.linalg.norm(tips - wrist, axis=1) < np.linalg.norm(knuckles - wrist, axis=1)
    return bool(np.all(tucked) and np.all(bend < .45))


def _unit(v):
    length = np.linalg.norm(v)
    if length < 1e-6:
        raise ValueError("Unclear palm")
    return v / length


def _hand_geometry(pixels, world, frame_size, focal):
    """Return translation in palm radii, a proper rotation and jaw gap in metres.

    Input pixels are unmirrored. MediaPipe world coordinates are hand centered.
    Use their geometry to correct foreshortening, not their absolute scale.
    """
    wrist, index, _, _, little = palm = -world[_PALM]  # right, up, toward
    across = index - little
    along = palm[1:].mean(axis=0) - wrist
    breadth, length = np.linalg.norm(across), np.linalg.norm(along)
    if min(breadth, length) < 0.02 or not 0.45 < breadth / length < 1.65:
        raise ValueError("Show the full palm")
    x = _unit(across)
    y = _unit(along)
    if abs(x @ y) > 0.65:
        raise ValueError("Unclear palm")
    z = _unit(np.cross(x, y))
    if abs(z[2]) < 0.48:
        raise ValueError("Reduce palm tilt")
    rotation = np.column_stack((x, np.cross(z, x), z))

    # Normalize size before fitting, since the model's metric scale can drift.
    local = palm - _WEIGHTS @ palm
    local /= np.sqrt(_WEIGHTS @ (local * local).sum(axis=1))
    rays = (frame_size / 2 - pixels[_PALM]) / focal
    centered = rays - _WEIGHTS @ rays
    energy = _WEIGHTS @ (centered * centered).sum(axis=1)
    if np.sqrt(energy) * focal < 0.024 * frame_size[0]:
        raise ValueError("Move closer to the camera")

    # A pinhole camera gives ray_i * (depth - z_i) = translation_xy + local_xy_i.
    # Subtract the weighted mean to eliminate translation, then fit one depth.
    adjusted = local[:, :2] + rays * local[:, 2:3]
    mean = _WEIGHTS @ adjusted
    depth = (_WEIGHTS @ ((adjusted - mean) * centered).sum(axis=1)) / energy
    residual = centered * depth - (adjusted - mean)
    if depth <= 1 or np.max(np.linalg.norm(residual, axis=1)) > 0.30:
        raise ValueError("Palm landmarks inconsistent")
    xy = (_WEIGHTS @ rays) * depth - mean

    # Normalize thumb/index tip spacing by palm size. A near pinch saturates
    # closed to allow for fingertip thickness and tracker noise.
    pinch = np.linalg.norm(world[4] - world[8]) / ((breadth + length) / 2)
    width = 0.080 * np.clip((pinch - 0.18) / (0.95 - 0.18), 0.0, 1.0)
    return np.array([xy[0], xy[1], -depth]), rotation, float(width)


class PalmEstimator:
    """Convert a MediaPipe HandLandmarkerResult to a calibrated hand pose."""

    def __init__(self, distance: float = 0.5, focal_px: float | None = None):
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("Calibration distance must be positive in metres")
        if focal_px is not None and (not np.isfinite(focal_px) or focal_px <= 0):
            raise ValueError("Focal length must be positive in pixels")
        self.distance = distance
        self.focal_px = focal_px
        self.calibrate()

    def calibrate(self):
        self._scale = None
        self._samples = []
        self._side = None
        self._resolution = None
        self._last_pose = None
        self._confirmed_at = None
        self._facing = None

    def _continuous_palm(self, obs):
        """Check the current measured pose independently of the left/right label."""
        if self._last_pose is None or self._confirmed_at is None:
            return False
        previous_time, position, rotation = self._last_pose
        dt = obs.timestamp - previous_time
        if not (0 < dt <= NOMINAL_GAP and obs.timestamp-self._confirmed_at <= MAX_LABEL_GAP):
            return False
        # Bound both translation and rotation between observations. A reflected
        # palm or a jump to another part of the frame cannot carry the lock.
        displacement = np.linalg.norm(obs.position-position)
        cos_angle = (np.trace(rotation.T @ obs.rotation)-1) / 2
        return displacement <= .018 + .65*dt and cos_angle >= np.cos(.30 + 2.5*dt)

    def observe(self, result, frame_shape, timestamp: float) -> Observation:
        obs = Observation(timestamp)
        height, width = frame_shape[:2]
        if self._resolution != (width, height):
            self.calibrate()
            self._resolution = (width, height)

        def reject(reason):
            self._samples.clear()
            self._last_pose = None
            self._confirmed_at = None
            if self._scale is None:
                self._side = None
            obs.reason = reason
            return obs

        if not result.hand_landmarks:
            return reject("No hand")
        if len(result.hand_landmarks) != 1:
            return reject("Show only one hand")
        if not result.handedness or not result.handedness[0]:
            return reject("Unclear handedness")
        side = result.handedness[0][0]
        obs.handedness = side.category_name
        if obs.handedness not in ("Left", "Right") or not .5 <= side.score <= 1:
            return reject("Unclear handedness")
        label_error = ""
        if side.score < .65:
            label_error = "Unclear handedness"
        elif self._side and self._side != obs.handedness:
            label_error = "Use calibrated hand or recalibrate"
        if label_error and self._scale is None:
            return reject(label_error)
        if (len(result.hand_world_landmarks) != 1
                or len(result.hand_world_landmarks[0]) != 21
                or len(result.hand_landmarks[0]) != 21):
            return reject("Incomplete landmarks")
        uv = np.array([(p.x, p.y) for p in result.hand_landmarks[0]], dtype=float)
        world = np.array([(p.x, p.y, p.z) for p in result.hand_world_landmarks[0]], dtype=float)
        if not np.isfinite(uv).all() or not np.isfinite(world).all():
            return reject("Invalid landmarks")
        if uv.min() < 0.005 or uv.max() > 0.995:
            return reject("Keep entire hand in frame")
        size = np.array((width, height))
        pixels = uv * size
        obs.palm_px = tuple(_WEIGHTS @ pixels[_PALM])
        obs.span_px = float(np.linalg.norm(pixels[5] - pixels[17]))
        focal = self.focal_px or width * np.sqrt(3) / 2  # approximate 60 degree horizontal FOV
        try:
            relative, obs.rotation, obs.width = _hand_geometry(pixels, world, size, focal)
        except ValueError as exc:
            return reject(str(exc))

        if self._scale is None:
            if abs(obs.rotation[2, 2]) < 0.86:
                return reject("Face palm toward camera")
            self._side = obs.handedness
            if self._samples and not 0 < timestamp - self._samples[-1][0] <= MAX_CALIBRATION_GAP:
                self._samples.clear()
            self._samples.append((timestamp, relative))
            # Use a moving window so a single early motion or noisy frame
            # need not restart the entire calibration.
            while len(self._samples) > 6 and timestamp - self._samples[1][0] >= .6:
                self._samples.pop(0)
            elapsed = timestamp - self._samples[0][0]
            obs.calibration = min(elapsed/.6, len(self._samples)/6, 1.)
            if elapsed < 0.6 or len(self._samples) < 6:
                obs.reason = f"Hold still at {100*self.distance:.0f} cm"
                return obs
            samples = np.stack([sample for _, sample in self._samples])
            depth = -np.median(samples[:, 2])
            lo, hi = np.quantile(samples, [.1, .9], axis=0)
            if (np.max(hi-lo) > .09*depth or
                    np.max(np.abs(samples[-1]-np.median(samples,axis=0))) > .06*depth):
                obs.calibration = 0.
                obs.reason = "Hold still to calibrate"
                return obs
            self._scale = self.distance / depth
            self._facing = np.sign(obs.rotation[2, 2])
            self._samples.clear()
            obs.calibration = None
        obs.position = relative * self._scale
        if np.sign(obs.rotation[2, 2]) != self._facing:
            return reject("Use calibrated hand or recalibrate")
        if label_error:
            if not self._continuous_palm(obs):
                return reject(label_error)
            # Only stabilize the label. Use this frame's full pose and pinch.
            obs.handedness = self._side
            obs.label_stabilized = True
        else:
            self._confirmed_at = timestamp
        self._last_pose = (timestamp, obs.position, obs.rotation)
        obs.fist = closed_fist(world)
        obs.valid = True
        return obs


class Tracker:
    """Synchronous detection, one caller for process(). Calibration may be requested from the UI."""

    def __init__(self, model_path: str, distance: float = 0.5, focal_px: float | None = None):
        import cv2
        import mediapipe as mp

        self._cv = cv2
        self._mp = mp
        self._estimator = PalmEstimator(distance, focal_px)
        self._reset = Event()
        self._last_ms = -1
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,  # detect a second hand so it can force a pause
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self._detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def calibrate(self):
        self._reset.set()

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> Observation:
        cv, mp = self._cv, self._mp
        rgb = cv.cvtColor(frame_bgr, cv.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._last_ms = max(self._last_ms + 1, int(timestamp * 1000))
        result = self._detector.detect_for_video(image, self._last_ms)
        if self._reset.is_set():
            self._reset.clear()
            self._estimator.calibrate()
        obs = self._estimator.observe(result, frame_bgr.shape, timestamp)
        # Only the preview is monochrome. MediaPipe always sees the full RGB input.
        gray = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
        obs.image = cv.cvtColor(cv.flip(gray, 1), cv.COLOR_GRAY2BGR)
        h, w = obs.image.shape[:2]
        color = (128, 255, 66) if obs.valid else (205, 215, 205)
        for landmarks in result.hand_landmarks:
            points = np.array([((1 - p.x) * w, p.y * h) for p in landmarks])
            if len(points) != 21 or not np.isfinite(points).all():
                continue
            pts = points.clip([0, 0], [w - 1, h - 1]).astype(np.int32)
            for chain in _CHAINS:
                cv.polylines(obs.image, [pts[list(chain)]], False, color, 2, cv.LINE_AA)
            center = tuple((_WEIGHTS @ pts[_PALM]).astype(int))
            cv.circle(obs.image, center, 6, color, -1, cv.LINE_AA)
            cv.line(obs.image, tuple(pts[4]), tuple(pts[8]), (255, 255, 255), 2, cv.LINE_AA)
            for i in (4, 8):
                cv.circle(obs.image, tuple(pts[i]), 4, (255, 255, 255), -1, cv.LINE_AA)
        return obs

    def close(self):
        self._detector.close()
