# frankanstain | Project roadmap

**Updated 16 December 2026** · Simulation only · [Setup and controls](README.md)

**Next feature · planned** — Show a fixed overhead view of the Franka and its table over the operator’s mirrored webcam feed. Start at **50% scene opacity**. Keep the existing six-axis hand control and pinch gesture. Prototype the overhead camera in MuJoCo first, then test a separate physical camera in the lab.

## Current status

| Stage | Status | Evidence or remaining work |
|---|---|---|
| FR3 motion and gripper | Verified in simulation | MuJoCo 3.3.7 passed nine scripted checkpoints. The native viewer followed the simulated joints and the jaws moved through 0–80 mm. |
| RGB hand control | Implemented, live validation pending | Synthetic landmark tests cover translation, rotation, pinch, losing the hand and re-engaging. MediaPipe processed a blank image. Measure accuracy and responsiveness with a real hand. |
| Depth comparison | Optional experiment | [Compare palm geometry and indoor Depth Anything V2 on the same recorded clip](DEPTH.md). Run this if real webcam depth proves unstable. |
| Overhead view and webcam overlay | **Planned** | Build the virtual tabletop and compare the overlay with separate views. |
| Physical overhead camera | Future lab trial | Test the camera as a video source before considering any physical arm control. |

The [scripted demo](examples/kinematic/demo.gif), [results](examples/kinematic/results.md) and [trajectory plot](examples/kinematic/tracking.png) use the offline kinematic model. To repeat the physics test, run `.\run.cmd --backend mujoco --verify` from this folder. The scripted results measure controller performance. The webcam experiments below measure how well a person can use it.

## Future development · overhead view and webcam overlay

### What the operator should see

Hold Space and move the palm to guide the gripper over a marked spot on the table. The webcam shows the hand. A semi-transparent top view shows the table, arm, jaws and target in the same window. A height indicator beside the gripper makes vertical motion visible even when the tool stays over the same spot. Pinch to close the jaws. Release Space to reposition the hand without moving the arm.

| Source | Placement | Role |
|---|---|---|
| Operator webcam | Fixed in front of the operator | Send the original RGB frames to MediaPipe. Mirror the preview for intuitive control. |
| Scene camera | Fixed above the tabletop on an independent support, separate from the arm and wrist | Show the work area, gripper, table edges and targets. Use a virtual camera in MuJoCo for the first prototype. |

Only the operator webcam drives hand tracking. Blend the two images **after** detection so the robot and objects never enter the hand detector. Changing the view or opacity must leave the requested pose, orientation and jaw opening unchanged.

### 1. Build the overhead view in MuJoCo

- [ ] Add a visible tabletop and five numbered targets inside the tested workspace. Keep two targets at the same X and Y with different heights.
- [ ] Place a fixed virtual camera above the table, independent of the orbiting viewer. Frame the whole task area throughout the arm’s motion. Check whether the forearm hides the jaws.
- [ ] Orient the overhead scene so +X moves right and +Y moves up on screen. Verify this with keyboard movements before connecting the hand. Preserve the selected camera mapping when changing views. With the default mirror controls, raising the palm lifts the tool along +Z.
- [ ] Use a white ring for the requested point and a green dot for the measured tool center. Show height above the tabletop in millimetres, jaw opening and the pause state. Keep an angled view available to check height and occlusion.

**Ready when** the operator can tell which point the arm is approaching, whether it is rising or descending, and whether the jaws are open, without moving the virtual camera.

### 2. Add the adjustable overlay

- [ ] Start with the mirrored webcam as the background. Draw the overhead scene on top at **0.50 opacity**. Provide a 0–100% slider and a quick reset to 50%. At 0% only the webcam is visible. At 100% only the overhead scene is visible. Draw status and markers last at full contrast.
- [ ] Offer a side-by-side view for comparison. Preserve image proportions and allow crop, rotation and offset adjustments without changing control gains.
- [ ] Keep the existing relative control. Each fresh Space press pairs the palm and current tool pose. The palm and gripper may appear in different pixels after re-centering. Use the projected target marker to show where the gripper is commanded to go.
- [ ] Timestamp both feeds. Display the age of the scene and flag a frozen or missing image. Hide stale imagery, pause the overlay trial and require a fresh Space press after recovery. Keep the existing hand-tracking timeout.

**Ready when** replaying the same recorded hand input at 0%, 50% and 100% produces identical commands. Test both a frozen scene and a lost hand. Neither should restart motion automatically.

### 3. Decide whether the overlay helps

Use the same five targets twice per condition, with the same gains, start pose and camera angle. Alternate the order of the views on the second round. Keep the target tolerance at 15 mm and the dwell time at half a second.

| Comparison | Record |
|---|---|
| Side by side, 50% overlay, overhead only | Hits out of 10, time per target, height errors, tracking pauses and hand-to-display delay |
| 25% and 75% scene opacity, if needed | Whether the fingers, jaws and target remain distinguishable against the table |
| Straight push and wrist tilt | Unintended sideways movement and changes in height while rotating in place |

Keep 50% as the initial setting. Select the preferred view based on repeatable accuracy, completion time and visibility. If the webcam background obscures objects, try drawing only the hand outline over the scene. After reaching is reliable, add a separate simulated task to grasp a cube, move it and release it inside a marked region.

### 4. Replace the virtual view with a lab camera

- [ ] With the lab team, choose a fixed overhead support detached from the robot. Check framing, shadows and occlusions with the robot stationary. Test recorded footage before a live feed.
- [ ] Align the tabletop using at least four known, non-collinear points and check accuracy on additional points. Repeat the calibration if the camera or table moves.
- [ ] A tabletop mapping only aligns points on that plane. To draw a marker on the raised tool, project its 3D position using the calibrated camera pose and intrinsics. Otherwise label the marker as the tool’s footprint on the table and show height separately.
- [ ] Repeat the visibility, delay and dropped-frame tests. Review the results with the professor before considering physical motion.

The first version needs one real webcam. The second physical camera is only needed for the lab video trial.

## Existing controls and next validation

| Hand action | Simulated tool response |
|---|---|
| Move right / left | +X / −X along the table |
| Move up / down in the preview | +Z / -Z above the table |
| Move toward / away from the webcam | -Y / +Y along the table |
| Press F or select Frontale / 3D | Inspect the front or angled view without changing control axes |
| Rotate the palm | Change tool orientation around three axes. Press O to lock rotation. |
| Pinch / spread thumb and index finger | Close / open the jaws. Match the current opening when resuming. |
| Close all four fingers for 1 s after a motion limit | Reset the simulator to the home pose with open jaws. Open the palm and press Space again to resume. |
| Hold / release Space | Engage relative motion / pause at the current pose |

Default translation gain is 0.5. Raising the palm by 10 cm requests a 5 cm rise. Compare hand and tool travel in the front view and check depth on the Y gauge. The original table mapping remains available with `--camera-map table`. The controller uses damped least-squares inverse kinematics to move seven joints while limiting speed, acceleration and motion range. Releasing Space, losing focus, an ambiguous or missing hand, a stalled stream or an invalid solution pauses control. Re-engaging sets a new reference.

### Validate the webcam before comparing views

Run **Prova-Webcam.cmd** first. Its 15-second report separates processing time, spacing between results, frame age at the controller and control-loop timing. Check for interruptions while holding Space and moving slowly. The simulator holds the current pose after 150 ms without a result. The deadline for disengagement adapts to 150–400 ms between results, with a 500 ms absolute frame age limit. Processing over 300 ms or a control tick over 150 ms also disengages control. The live course below retains a tighter performance target.

MediaPipe reports landmark depth relative to the wrist and world landmarks centered on the hand. The current estimator fits the wrist and four knuckles to the camera image. A known calibration distance supplies scale. The simple intuition is that a hand appearing 25% larger at the same orientation has moved from approximately 50 cm to 40 cm. Palm orientation helps correct for tilt.

| Test | Procedure | Proposed target |
|---|---|---|
| Depth | Calibrate at 50 cm. Move to measured 40 cm and 60 cm marks five times each. | At least 9 correct directions out of 10 and median absolute displacement error ≤ 2 cm in hand space. |
| Stillness and tilt | Hold for 10 seconds, tilt in place, then sweep sideways at constant distance. | For 95% of still samples the requested tool stays within 5 mm of its median. Tilt and sweep cause at most 10 mm of false Z or an explicit pause. Count pauses. |
| Live course | Visit the five targets twice and hold each for half a second. | At least 9 of 10 hits within 15 mm, 20 valid updates/s and a 95th percentile below 150 ms from frame receipt to target update. Measure display delay separately. |
| Interruption | Release Space, switch windows, hide the hand, freeze the feed and introduce a second hand. | Every case pauses the controller. No jump or automatic restart. |

## Physical robot integration · separate review

Confirm the lab’s FR3 revision, mounted tool, tool-center offset, controller and operating procedures. If the lab uses ROS 2, review a separate adapter for the lab’s approved controller through `franka_ros2`. Keep camera processing and rendering outside the 1 kHz Franka Control Interface loop. Physical operation requires a supervised review of workspace, stopping behavior and emergency stop. The overlay and software pause are simulation aids.

## Technical references

- [MediaPipe Hand Landmarker outputs](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python) and [OpenCV camera geometry](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
- [Franka simulation model selection](https://franka.de/models-and-simulation) and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- [MuJoCo Python interface](https://mujoco.readthedocs.io/en/stable/python.html) and [tool-point Jacobian](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-jacsite)
- [Depth Anything V2 metric models](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/README.md)
- [Franka Control Interface](https://frankarobotics.github.io/docs/overview.html) and [Franka ROS 2 integration](https://github.com/frankarobotics/franka_ros2)
