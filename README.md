# frankaCV

Control a simulated Franka Research 3 with one RGB webcam. Move your palm in three directions, turn your wrist to rotate the tool, and pinch to close the two jaws. The program runs entirely on a simulator. It has no connection to physical robot hardware.

[Watch the 18-second demo](examples/kinematic/demo.gif) · [See the measured errors](examples/kinematic/results.md) · [Compare requested and measured motion](examples/kinematic/tracking.png)

![Black, white and green simulator dashboard](examples/anteprima.png)

## Open the native MuJoCo viewer on Windows

Double-click **MuJoCo-Viewer.cmd** to start the scripted demo with MuJoCo physics. Place the two windows side by side. The MuJoCo window shows the FR3 meshes and the frankaCV window accepts the controls. Click frankaCV before using the keyboard. Click its **1 Demo** button to restart if the demo was paused when you moved the windows.

Press **2** and hold **Space + E** for half a second to lift the tool. Keep Space down and use **C** to close the jaws and **V** to open them. Release Space to stop. Press **3** to switch to the webcam. Changing modes resets the arm.

For a repeatable numerical test without any windows or webcam, run `.\run.cmd --backend mujoco --verify` in PowerShell in this folder. It prints position, rotation and gripper errors for nine stages and ends with PASS or FAIL.

## First run on Windows

1. **Double-click `run.cmd`** in this folder. The prepared environment includes the offline demo and keyboard mode. Press **2** and hold **Space + E**. The tool should rise. Release Space and it should stop.
2. **Close the demo, then double-click `camera.cmd`**. On the first run, leave the terminal open while it installs dependencies, downloads the models and checks the MuJoCo simulation. This needs an internet connection. If setup is interrupted, run it again to resume. The full setup can also be run separately with `setup.cmd`.
3. Place a stationary webcam facing you. Show **one open palm, about 50 cm from the lens**, fingers visible, with the palm facing the camera. Keep it still for about one second. The preview is mirrored. Allow camera access if prompted.
4. Wait for **Pronto** in the top right of frankaCV. **Hold Space** or hold the **Tieni premuto qui** button with the mouse. When the status reads **Controllo attivo**, raise your palm slowly about 10 cm while keeping it the same distance from the lens. With the default gain the tool should rise about 5 cm. Tilt or turn your hand to rotate the tool. Bring the thumb and index fingertip together to close the jaws. Separate them to open.
5. Release Space to reposition your hand. Hold it again to take a new reference. If the jaw opening and your pinch differ, match the displayed opening first. This prevents a sudden release. Press **K** to recalibrate after changing hands or moving the camera.

The demo and keyboard modes need no webcam. Live frames stay on the computer. Logging is off by default. Switching away from Camera closes the capture stream.

## Front view and mirror controls

Webcam mode starts in **Frontale**. The mirrored preview and the robot share screen directions. X points right and Z points up. Moving toward the camera brings the tool toward you along negative Y. **Profondità Y** shows this depth relative to the home position. The green dot marks the measured tool and the white ring its target. The preview is monochrome. The detector receives the original RGB frames.

The **Mano / Pinza** comparison shows estimated hand travel and measured tool travel in millimetres from the latest press. It remains visible after release. With the default gain a 100 mm rise of the hand should produce about 50 mm of tool motion on the Z row. Press **F** or click **Frontale** or **3D** to inspect depth and jaw opening. Changing the view preserves the command mapping and the current reference.

To restore the original tabletop controls, run `.\camera.cmd --camera-map table`. In that mapping, palm up commands +Y, and moving toward the lens commands +Z. This option starts in the angled view. Both mappings use the same keyboard controls.

## Return home after a limit

When **Limite raggiunto** appears in webcam mode, keep the same hand visible and curl all four fingers into a fist for **one second**. You can release Space before making the fist. If the hand was already closed at the stop, open it first. Watch the green **RESET** bar. Opening your hand, losing tracking or switching windows cancels the countdown.

The gesture resets the simulated joints immediately and opens the gripper. It preserves calibration, view, rotation lock and course score. Release the key or mouse button, open the palm and wait for **Pronto** before pressing again. The gesture is available after a joint, workspace or orientation limit, an unreachable target or predicted contact. A pinch alone never triggers it. **R** remains available for a full simulation reset.

## Check the webcam on this PC

Close other copies of frankaCV and double-click **Prova-Webcam.cmd**. It starts the camera with MuJoCo physics in a single window. Show one open palm about 50 cm away. Wait for **Pronto**, hold **Space**, then slide the palm slowly sideways about 8 cm. At the default gain, X should change by about 4 cm. Release Space to stop.

The title bar counts 15 seconds from the first tracking result. When it says **Report salvato in runs**, you can keep using the simulator. The local `runs/webcam_*.txt` report contains timings, tracking status counts and reasons for stops. Compare the time the command was held with active control time. **Etichette stabilizzate** counts results that used palm continuity to resolve a brief left/right classification error. The report stores no images, landmarks or pose coordinates. Exiting early saves a partial report if measurements are available. For ordinary sessions use **camera.cmd**.

## Controls

| Key or gesture | Action |
|---|---|
| 1 / 2 / 3 | Scripted demo / keyboard / webcam. Switching mode resets the simulated arm. |
| Space | Hold to move in keyboard and webcam modes. Toggles play and pause in the demo. |
| A / D or palm left / right | −X / +X along the table |
| S / W or palm toward / away from lens | -Y / +Y along the table |
| Q / E or palm down / up | -Z / +Z above the table |
| Up / Down, Right / Left, X / Z | Positive / negative rotation about world X, Y, Z respectively |
| C / V or pinch / spread | Close / open the gripper between 0 and 80 mm |
| Closed fist for 1 s after a limit | Return the simulation to the starting pose with open jaws |
| O | Lock or unlock orientation while keeping gripper control. Release and re-engage. |
| R / K | Reset simulation / recalibrate camera |
| F | Toggle front and angled views. Also updates the optional native viewer. |
| Mouse drag in scene | Orbit the view |
| Esc | Exit |

The **white ring** is the filtered target. The **green dot** is the actual tool point between the jaws. Rx, Ry and Rz show the components of a rotation vector relative to home in degrees. The tool axes turn with the wrist. The small axes at lower left stay aligned with the world.

**Try the course.** In keyboard or camera mode, bring the green dot within 15 mm of the centre of the green brackets and stay there for half a second. Five targets repeat twice. The first pair shares X and Y, so changing only height is enough. Orbit the view if two points overlap on screen.

## What has been tested

The included example uses scripted palm poses and the offline kinematic model. It visits five position targets, then tests all three rotations and a full close and reopen. All nine checkpoints passed. The largest settled errors were 1.46 mm for position, 0.93° for orientation and 0.78 mm for jaw opening. The [telemetry](examples/kinematic/telemetry.csv) contains 1,080 samples.

MuJoCo 3.3.7 passed the nine-stage verification on this Windows installation. The native viewer tracked the simulated joints across 90 sampled states, including full gripper travel. A simulation with synthetic hand landmarks verified that holding Space during calibration allowed a 10 cm palm translation to move the tool about 4.9 cm. In a separate test with delayed synthetic landmarks at about 10 Hz, the dashboard and MuJoCo tracked an 8 cm hand movement with about 4 cm of tool travel. MediaPipe loaded the hand model and processed a blank image. Live webcam accuracy and the optional depth network remain unverified. If only the hand tracker is available, the camera launcher attempts a kinematic session and prints a warning. The backend in use appears under the robot name.

## Troubleshooting

| Symptom | What to do |
|---|---|
| Camera unavailable | Close programs using the webcam. Check Windows camera permissions for desktop apps. Try camera index 1 using the command below. |
| Arm stays paused | Check the message below the arm. Release the key or mouse button and wait for **Pronto**, then hold again. A press during initial calibration can wait up to two seconds while the same palm stays visible. Losing tracking or focus always requires a new press. |
| Unclear handedness / Use calibrated hand or recalibrate | Keep one palm facing the camera, with thumb and wrist visible. If you have changed hands or the warning persists, release Space and press **K** to calibrate again. |
| Too much rotation or depth movement | Press O to isolate translation. Try lower gains. Turn the palm back toward the camera if prompted. |
| Frequent pauses | Run **Prova-Webcam.cmd**. The camera panel shows tracking results per second (Hz) and processing time (ms). Read the status below the arm. Three consecutive valid tracking results enable control. |
| Flusso video interrotto / Elaborazione oltre 300 ms | The stream stalled or processing took too long. Close competing apps, use just the dashboard and re-engage after **Pronto**. |
| Grip stays closed on re-entry | Pinch until the displayed and observed openings match, then open your fingers. |
| Interrupted download or missing files | Rerun `setup.cmd`. To start the offline version explicitly, run `.\run.cmd --backend kinematic`. |
| Copied or moved project | Virtual environments use absolute paths. On a new machine start from the source folder without the old `.venv`. Use 64-bit Python 3.12 with Tcl/Tk or uv, then run `setup.cmd`. |

## Commands

Use PowerShell in this folder. Each command is independent. Choose new names for CSV logs and export directories.

```powershell
.\run.cmd --backend kinematic --mode manual
.\camera.cmd --camera 1 --distance 0.50
.\camera.cmd --gain 0.35 0.35 0.30 --rotation-gain 0.60 --log runs\trial01.csv
.\run.cmd --backend mujoco --native
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m frankacv --backend mujoco --verify
.\.venv\Scripts\python.exe -m frankacv --backend kinematic --export runs\trial02
```

The optional `--native` flag opens a second window showing the original MuJoCo meshes. It uses a separate copy of the simulation state. Keep keyboard focus on the frankaCV window to move the arm. For calibrated cameras, `--focal-px` takes the focal length in pixels at the actual capture resolution. Otherwise the program estimates it using a 60° horizontal field of view.

## Design and limits

- **[Vision](frankacv/vision.py)** uses MediaPipe Hand Landmarker. It fits the wrist and four knuckles to a pinhole camera, using the estimated 3D palm orientation to compensate for tilt. A known calibration distance supplies scale. It derives grip from thumb-to-index distance relative to hand size. A single RGB image cannot guarantee absolute distance. See [the optional depth experiment](DEPTH.md) to compare a second estimator on a local clip.
- **[Control](frankacv/control.py)** applies relative palm movement, smoothing and deadbands. Damped least-squares inverse kinematics resolves a six-axis tool request into seven joint commands. Position is bounded around home and rotation is limited to 65° from home. A short gap between frames is tolerated. Tracking loss, ambiguous hands, invalid requests, focus loss and predicted contact stop motion and require a fresh Space press.
- **[Kinematics](frankacv/kinematics.py)** uses FR3 joint transforms with approximate collision volumes and ideal joint tracking. **[Physics](frankacv/physics.py)** adds MuJoCo actuators, gravity compensation, collision geometry and a two-slide gripper to the Menagerie FR3. The dashboard renders measured joint positions for either backend. The hand is a simplified model. No object manipulation task or physical gripper calibration is included.
- **[Session](frankacv/session.py)** uses the newest frame for tracking and preserves a missed detection until the controller sees it. The optional `--log` CSV includes target and measured poses in metres and radians, jaw opening, timing and status. For camera input, `latency_ms` measures processing from driver delivery to result. `frame_age_ms` also includes the time since that result. Both exclude exposure and display delay.
- **Camera timing** allows 150–400 ms between results based on the recent tracking rate. After 150 ms without a result the simulator holds the measured arm and jaw pose. A new valid result within the allowed interval can continue the same press. The controller disengages if that interval expires, frame age exceeds 500 ms, processing takes over 300 ms or the controller stalls for over 150 ms. A missing or ambiguous hand disengages immediately.
- **Hand tracking** requires a confident left/right label for calibration and reacquisition. After calibration, brief classification changes are tolerated for up to 250 ms from the last confident match. This requires one fully visible palm with consistent facing, position and rotation, and no gap longer than 150 ms between samples. Each update uses the current pose and pinch. Losing the hand or detecting two hands clears this continuity check immediately.
- **[Verification](frankacv/validate.py)** runs a controlled sequence without accessing the webcam, compares actual motion with the intended endpoints, and optionally writes a GIF, CSV, plot and results table.

The lab's precise FR3 revision and mounted tool remain unconfirmed. This project uses the original single-arm FR3 model with a 103.4 mm tool offset from the flange. The keyboard pause and software checks are simulation features. Any real-robot integration would be a separate supervised project.

## Model sources

[MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python) · [Pinned FR3 MJCF and license](https://github.com/google-deepmind/mujoco_menagerie/tree/469893211c41d5da9c314f5ab58059fa17c8e360/franka_fr3) · [Franka simulation models](https://franka.de/models-and-simulation) · [MuJoCo Python](https://mujoco.readthedocs.io/en/stable/python.html)

[Project roadmap and planned overhead webcam overlay](PROJECT_PLAN.md)
