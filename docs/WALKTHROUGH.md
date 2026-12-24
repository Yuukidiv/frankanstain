# frankanstain · Code walkthrough

[Watch the 90-second video](media/walkthrough.mp4) · [Architecture](ARCHITECTURE.md) · [Setup](../README.md)

The video shows the 18-second MuJoCo demo five times. The hand is a diagram of the scripted input. The values next to the arm are measured in the simulation. The English captions below explain how live tracking reaches the same controller.

## 00:00 · One hand, seven joints

[`Session.step` in session.py](../frankanstain/session.py)

Move the tool along three axes, rotate it about each axis and pinch to close the jaws. These scripted palm poses enter the same controller as webcam input. The arm is simulated in MuJoCo.

## 00:10 · Find the palm

[`PalmEstimator.observe` in vision.py](../frankanstain/vision.py)

In camera mode, MediaPipe finds 21 landmarks. The wrist and four knuckles define the palm. Hold still at 50 cm to set the scale. Apparent palm size and tilt help estimate depth from one RGB view.

## 00:20 · Set a reference

[`Clutch.press` in control.py](../frankanstain/control.py)

When the dashboard says Pronto, hold Space. The controller remembers your hand and the current tool pose. Release Space to hold the arm. Move your hand to a comfortable spot and press again to start from there.

## 00:30 · Map the axes

[`Clutch._map` in control.py](../frankanstain/control.py)

In mirror mode, right moves along +X, up along +Z and motion toward the lens along −Y. With the default gain, lifting your hand by 100 mm requests a 50 mm rise. Smoothing softens the transition.

## 00:40 · Turn and pinch

[`Clutch._map` in control.py](../frankanstain/control.py)

Wrist rotation is relative to the starting palm. A 20° turn requests 17° at the default rotation gain. Thumb and index spacing sets jaw width. On re-entry, match the current gap before changing the grip.

## 00:50 · Solve for the joints

[`Motion._integrate` in control.py](../frankanstain/control.py)

The Jacobian maps seven joint speeds to six tool velocities. The controller solves this in reverse. A damped inverse limits large corrections. The second term gently biases spare motion toward home.

## 01:00 · Advance the model

[`Physics.advance` in physics.py](../frankanstain/physics.py)

Before sending a joint target to MuJoCo, the controller checks joint limits and predicts contact. MuJoCo advances in 2 ms steps. The dashboard reads back the simulated pose so you can see tracking error.

## 01:10 · Stop and recover

[`Clutch.stop` in control.py](../frankanstain/control.py)

If tracking fails, the controller holds the measured pose. Show an open palm, release Space and press again. After a motion limit, hold a new fist for one second to reset the simulation. R also returns the arm home.

## 01:20 · Repeat the test

[`verify` in validate.py](../frankanstain/validate.py)

Run this command to replay 18 seconds of scripted motion. Each of the nine poses has time to settle. All nine passed. The values shown are the largest settled errors in this run. Webcam accuracy needs a separate test.

Run `.\run.cmd --backend mujoco --verify` from PowerShell after setup. The largest errors were 1.460 mm in position, 0.929° in orientation and 0.783 mm in jaw width.

[Open the full controls and troubleshooting guide](../USAGE.md)
