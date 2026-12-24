# frankanstain

Control a simulated **Franka Research 3** with one RGB webcam. Raise your palm to lift the tool, turn your wrist to change its orientation, and pinch to close the gripper. MediaPipe tracks the hand and a Python controller moves the seven joints in MuJoCo.

**[Watch the 90-second code walkthrough](https://raw.githubusercontent.com/Yuukidiv/frankanstain/main/docs/media/walkthrough.mp4)** · [English transcript](docs/WALKTHROUGH.md) · [Guida in italiano](GUIDA_PROGETTO.md) · [18-second demo GIF](examples/kinematic/demo.gif)

[![frankanstain dashboard showing the simulated arm, virtual palm, tool pose and jaw width during the roll stage](examples/anteprima.png)](docs/media/walkthrough.mp4)

The dashboard is in Italian. The green dot marks the measured tool position and the white ring marks the target. The screenshot and video use scripted palm poses. The video has English captions and no audio.

## Try it on Windows

Use **64-bit Python 3.12 or 3.11** with Tcl/Tk, Git and an internet connection for setup. The first demo works without a webcam. Run these commands in PowerShell.

```powershell
git clone https://github.com/Yuukidiv/frankanstain.git
cd frankanstain
.\setup.cmd auto
.\MuJoCo-Viewer.cmd
```

Setup creates `.venv`, installs [pinned packages](requirements.txt), downloads the [hand tracker and FR3 assets](fetch_assets.py), and runs the tests. Wait for **Setup complete**. If a download stops, rerun `.\setup.cmd auto`.

The launcher opens the dashboard and the MuJoCo mesh viewer. **Click the frankanstain dashboard** to give it keyboard focus. Press **2** and hold **Space + E** for half a second. The tool should rise. Release Space to hold its position.

| Start from PowerShell | What opens |
|---|---|
| `.\run.cmd` | Dashboard with a repeating 18-second demo |
| `.\run.cmd --backend kinematic --mode manual` | Keyboard control with ideal joint tracking |
| `.\camera.cmd` | Mirrored webcam and dashboard with MuJoCo physics after setup |
| `.\camera.cmd --native` | Webcam control plus the MuJoCo viewer |

## Move the arm with your hand

1. Press **3** in the dashboard. Show one open palm about **50 cm** from a stationary webcam, including your wrist and fingertips. Hold still for a second.
2. Wait for **Pronto** (ready). **Hold Space** or the on-screen **Tieni premuto qui** button. Move when **Controllo attivo** appears.
3. Lift your palm slowly by 10 cm. At the default gain, the tool should rise about 5 cm. Release Space to reposition your hand. Press again to set a fresh reference.

| Hand movement in the mirrored view | Robot command |
|---|---|
| Right / left | +X / −X |
| Up / down | +Z / −Z |
| Toward / away from the lens | −Y / +Y |
| Turn or tilt the palm | Rotate the tool. **O** locks or unlocks rotation. |
| Pinch / spread thumb and index finger | Close / open the jaws over 0–80 mm. Match the current opening when resuming. |
| Hold a new fist for one second after **Limite raggiunto** | Return home with open jaws. **R** also resets the simulation. |

Press **F** to switch views and **K** to recalibrate. If tracking drops, release Space, show your palm again and wait for **Pronto**. For frequent pauses, run `.\Prova-Webcam.cmd` for a 15-second local timing report. Frames stay on your machine. The report saves no images.

## How it works

<p align="center">
  <img src="docs/media/mujoco.png" width="640" alt="MuJoCo rendering of the Franka Research 3 with the simulated parallel gripper during a sideways move">
</p>

The webcam estimates depth from the apparent size and orientation of the palm at a known starting distance. The controller measures changes from the last Space press, filters small movements and solves for joint speeds using damped least squares. The MuJoCo model simulates the resulting motion and a simplified gripper.

**Simulation only.** There is no physical robot connection. A single RGB camera gives an estimate of depth. The optional depth network runs on recorded clips, and the overhead camera overlay is on the roadmap.

## Check the result

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\run.cmd --backend mujoco --verify
```

The verification replays scripted palm poses at 60 Hz. All nine checkpoints passed with MuJoCo 3.3.7 on Windows. For each quantity, the table shows the largest error recorded across the nine stage endpoints. Live webcam accuracy requires a separate measurement.

| Quantity | Largest settled error | Pass limit |
|---|---:|---:|
| Tool position | 1.460 mm | 5 mm |
| Tool orientation | 0.929° | 3° |
| Jaw opening | 0.783 mm | 2 mm |

Compare with the [kinematic results](examples/kinematic/results.md), [tracking plot](examples/kinematic/tracking.png) and [sample telemetry](examples/kinematic/telemetry.csv).

## Documentation

- [Controls, setup and troubleshooting](USAGE.md) covers keyboard shortcuts, camera choices, gain tuning, local logs and exports.
- [Code walkthrough](docs/WALKTHROUGH.md) links each video chapter to its source file. [Download the MP4](docs/media/walkthrough.mp4).
- [Architecture and worked example](docs/ARCHITECTURE.md) traces a hand movement through calibration, motion control, inverse kinematics and simulation.
- [Guida al progetto in italiano](GUIDA_PROGETTO.md) spiega il codice e come provare il simulatore.
- [Depth experiment](DEPTH.md) compares palm geometry and Depth Anything V2 on local recordings.
- [Project roadmap](PROJECT_PLAN.md) describes the planned tabletop camera and adjustable overlay.

The [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python) and the [FR3 model from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/469893211c41d5da9c314f5ab58059fa17c8e360/franka_fr3) are downloaded during setup. Refer to the upstream projects for their terms and model licenses.
