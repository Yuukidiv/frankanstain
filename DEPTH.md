# Does the second depth model help?

Use the **same recorded clip** for both methods. This optional benchmark reads a local video, prints a validation summary and saves measurements to a CSV. It never opens the webcam or sends frames to an online service. It does not change the live controller.

## Record a repeatable test

1. Keep the camera and zoom fixed. Mark 40, 50 and 60 cm from the lens with a ruler. Use a constant frame rate, preferably 30 fps. Save the original image without overlays.
2. Show one open hand facing the camera at 50 cm from the first frame through 1.5 s. This allows the palm tracker to calibrate. Keep the same hand visible throughout.
3. Hold the palm at 40 cm around 3 s, then 60 cm around 5 s. Stay still for at least 0.3 s on either side of each timestamp. Keep recording past the last hold. For the full test, alternate 40 and 60 cm five times each.
4. For a tilt test, add a mark at 50 cm while rotating the wrist in place. Check for unwanted displacement or a tracking pause on that row.

## Run from the frankanstain folder in PowerShell

Use the project's camera environment, including OpenCV, MediaPipe and `assets/hand_landmarker.task`. Supply the clip path and pairs of **seconds:metres** at the centers of the holds. The first pair sets the calibration distance. Replace the example timestamps with your own.

```powershell
.\.venv\Scripts\python.exe -m frankanstain.depth_bench .\hand.mp4 --marks 1:0.50 3:0.40 5:0.60 --out palm.csv
```

To compare both methods, install these extra dependencies once. The first run with `--metric` downloads the [Depth Anything V2 Metric Indoor Small checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) trained on Hypersim. Inference runs locally on CUDA when available, otherwise on CPU.

```powershell
.\.venv\Scripts\python.exe -m pip install "torch>=2.6,<3" "transformers>=4.49,<5" pillow safetensors
.\.venv\Scripts\python.exe -m frankanstain.depth_bench .\hand.mp4 --marks 1:0.50 3:0.40 5:0.60 --metric --out comparison.csv
```

Use a new CSV name on repeat runs. If you have calibrated your camera, add `--focal-px` followed by the focal length in pixels at the clip resolution.

## Read the results

Each row covers ±0.15 s around one mark. Both methods require a valid palm. The metric estimator samples the median depth near its center. At least three valid frames and half the frames in a window are required. An incomplete result exits with code 1 and leaves missing measurements blank. Check the hand visibility and timestamps before repeating.

| CSV column | Meaning |
|---|---|
| `frames`, `valid` | Frames in the window and usable measurements |
| `estimate_m` | Median estimated distance from lens to palm |
| `displacement_m` | Change from that method's first mark. A 10 cm push toward the camera gives −0.10 m. |
| `abs_error_m` | Absolute difference between measured and expected displacement, in metres |
| `jitter95_m` | 95th percentile of deviations from the window median, in metres |
| `median_ms` | Median processing time per valid frame including tracking and, for metric rows, depth inference. Excludes video decoding and simulation. |

For ten moves from the reference, aim for **at least nine correct directions and a median displacement error of at most 2 cm**. Missing moves count against direction accuracy and are excluded from the error median. Marks at the original distance are left out of the movement summary. Inspect those rows separately for drift. Prefer the palm tracker when the extra model does not improve the test or introduces too much delay.
