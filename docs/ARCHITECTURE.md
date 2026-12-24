# From a webcam frame to seven joint targets

[Quick start](../README.md) · [Walkthrough with timestamps](WALKTHROUGH.md) · [Control reference](../USAGE.md)

Start in [`__main__.py`](../frankanstain/__main__.py). The launcher builds a simulation backend, then starts either the interactive [application](../frankanstain/app.py) or a [headless verification](../frankanstain/validate.py). The interactive loop calls `Session.step(now, dt)`. Each tick reads an input, updates the controller and measures the resulting tool pose.

```mermaid
flowchart TD
  A["Webcam"] --> B["MediaPipe and palm geometry"]
  B --> C["Observation"]
  D["Keyboard or scripted demo"] --> C
  C --> E["Clutch and pose filter"]
  E --> F["Inverse kinematics and limit checks"]
  F --> G["MuJoCo physics"]
  F --> H["Ideal kinematics"]
  G --> I["Measured joints, tool pose and jaw gap"]
  H --> I
  I --> J["Dashboard and optional log"]
```

## 1. Estimate a pose from one camera

[`Camera`](../frankanstain/session.py) captures frames on a worker thread. A second worker always takes the latest frame, so processing delays do not build a queue. A missed detection stays available until the controller reads it, even if a good observation follows immediately.

[`Tracker.process`](../frankanstain/vision.py) converts OpenCV frames to RGB and runs MediaPipe in video mode. It asks for up to two hands so that a second hand can trigger a pause. `PalmEstimator.observe` uses the wrist and four finger bases (landmarks 0, 5, 9, 13 and 17) to estimate the palm's centre and orientation.

The estimator fits a palm of normalized size to image rays, compensating for tilt with the 3D landmarks. It collects at least six samples over at least 0.6 seconds. The median estimated depth during that hold sets the conversion to metres. If your hand is 40 cm away, use `.\camera.cmd --distance 0.40`. The wrong distance changes the scale of every movement. A measured focal length in pixels at the capture resolution can be supplied with `--focal-px`.

The output is an `Observation` containing a timestamp, validity, handedness, position in metres, a rotation matrix, requested jaw width and fist state. The scripted demo constructs observations directly. This makes its motion repeatable but leaves the camera and landmark estimator outside that test.

## 2. Map a 10 cm lift

In [`Clutch.press`](../frankanstain/control.py), pressing Space first holds the measured arm pose. The controller remembers that pose as `base` and the current palm observation as `anchor`. Subsequent samples are relative to that press. The mirrored camera axes are right, up and toward the lens.

| Step | Value in metres |
|---|---|
| Palm displacement from the anchor | `(0, +0.100, 0)` |
| Convert to robot coordinates with `MIRROR_TO_WORLD` | `(0, 0, +0.100)` |
| Multiply by the default gain of 0.5 | `(0, 0, +0.050)` |
| Add to a tool starting at 0.549 m in Z | `0.599 m` requested height |

`Clutch._map` applies smoothing with a 58 ms time constant and ignores small target changes. The measured position approaches the request over multiple updates. Release Space to stop and start a new reference. Changing the view with **F** changes only the display. The optional `--camera-map table` changes the control axes.

## 3. Turn the wrist and close the jaws

The controller computes the relative rotation `R_now @ R_anchor.T` and converts it to a rotation vector. It maps the vector into robot coordinates, applies a gain of 0.85 and composes the result with the tool's starting orientation. For example, a 20° wrist turn requests 17° before filtering. The dashboard displays rotation-vector components relative to home.

Landmarks 4 and 8 give thumb-to-index distance. Dividing by a palm-size estimate reduces the effect of hand size. A normalized distance of 0.18 or less closes the jaws. At 0.95 or more the opening reaches 80 mm. When re-engaging, the grip stays at its current width until the estimate comes within 5 mm of that width or crosses it. This lets you reposition your hand without unexpectedly opening the jaws.

## 4. Resolve six tool velocities into seven joint rates

[`Motion._integrate`](../frankanstain/control.py) asks the simulator for the ideal pose and the 6 × 7 Jacobian at the commanded joint angles. The six rows describe linear and angular tool velocity. The controller weights the angular rows and angular error by a 0.20 m lever arm, then computes a damped inverse.

```python
ji = np.linalg.solve(j @ j.T + .018**2 * np.eye(6), j).T
posture = .18 * (self.sim.home - self.q)
v = ji @ twist + (np.eye(7) - ji @ j) @ posture
```

The first term moves the tool toward the target. Damping reduces the joint rates requested near singular configurations. The second term uses the arm's redundant motion to bias the joints toward home. With damping the projection is approximate. Joint speed, acceleration and gripper speed are limited before the controller tests the candidate joint angles and checks for contact.

| Backend | What happens when the command passes |
|---|---|
| [`Kinematics`](../frankanstain/kinematics.py) | Applies the commanded pose with ideal joint tracking and approximate collision volumes. Useful for testing mapping and inverse kinematics. |
| [`Physics`](../frankanstain/physics.py) | Checks a separate preview state, drives seven joints and two finger slides, and advances MuJoCo in 2 ms steps. Fractions of a step carry into the next call. |

[`View.draw`](../frankanstain/view.py) renders measured joint positions for both backends. In MuJoCo the actual tool can lag behind the filtered target. The optional native viewer shows a copy of the physics state. Keep keyboard focus on the dashboard.

## 5. Understand pauses and resets

- **Ready.** Three fresh, valid tracking results allow motion. An early press can wait up to two seconds while the same hand remains visible during calibration.
- **Short delay.** After 150 ms without a new result the controller holds the measured pose. A valid sample may resume the same press within an adaptive 150–400 ms gap.
- **Tracking lost.** A missing or ambiguous hand, expired gap, frame older than 500 ms or processing time above 300 ms disengages control. Release Space and press again after tracking recovers.
- **Motion limit.** A joint, workspace, orientation, unreachable target or predicted contact stop enables the camera reset gesture. Make a fresh fist for one second. A pinch alone does not count. The simulator resets immediately with open jaws. Open the hand and release the control before starting again.

These checks are for a simulation. The project implements neither a hardware driver nor a real-world safety controller.

## 6. Reproduce the checks

Run from the repository root after [setup](../README.md#try-it-on-windows). Choose a fresh directory name for each export.

```powershell
.\.venv\Scripts\python.exe fetch_assets.py --offline
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\run.cmd --backend mujoco --verify
.\run.cmd --backend kinematic --export runs\example01
```

The [verifier](../frankanstain/validate.py) replays nine two-second stages at 60 Hz. It compares the measured pose with each intended endpoint in `COURSE`, including the effects of filtering and actuator lag. It checks for contact every tick and requires at least five course hits. Every endpoint must fall within 5 mm of the target position, 3° of its orientation and 2 mm of the jaw opening.

The export includes a GIF, CSV, plot and results table. Compare the [example plot](../examples/kinematic/tracking.png) with the [checkpoint table](../examples/kinematic/results.md). A small settled error can coexist with a larger error during movement. For live tracking, use [the webcam diagnostic](../USAGE.md#check-the-webcam-on-this-pc) and compare the reported frame times with the pause conditions above.
