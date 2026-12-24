"""Compare palm-scale depth with optional indoor metric depth on a local clip."""

import argparse
import csv
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np

from .vision import Tracker


MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
HAND_MODEL = Path(__file__).resolve().parents[1] / "assets" / "hand_landmarker.task"
WINDOW = 0.15  # seconds either side of each mark


def load_metric():
    """Load PyTorch only when explicitly requested. Return depth in metres."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(MODEL, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL, use_safetensors=True)
    if model.config.depth_estimation_type != "metric":
        raise ValueError("This benchmark requires a metric model")
    model.to(device).eval()

    @torch.inference_mode()
    def predict(bgr):
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        depth = model(**inputs).predicted_depth
        image = torch.nn.functional.interpolate(
            depth[:, None], size=bgr.shape[:2], mode="bicubic", align_corners=False
        )
        return image[0, 0].cpu().numpy()

    return predict


def palm_depth(image, obs):
    """Sample a square centred on the palm in the original unmirrored frame."""
    x, y = map(round, obs.palm_px)
    radius = max(1, round(0.10 * obs.span_px))
    patch = image[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
    samples = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(samples)) if samples.size else None


def parse_marks(tokens):
    try:
        marks = [tuple(map(float, s.split(":"))) for s in tokens]
        if len(marks) < 2 or any(len(m) != 2 or not np.isfinite(m).all() for m in marks):
            raise ValueError
    except ValueError:
        raise ValueError("Provide at least two marks like 1:0.50 3:0.40") from None
    if marks[0][0] < 0.8 or any(d <= 0 for _, d in marks):
        raise ValueError("Allow 0.8 s for calibration and use positive distances in metres")
    if any(b[0] - a[0] <= 2 * WINDOW for a, b in zip(marks, marks[1:])):
        raise ValueError("Marks must increase by more than 0.30 seconds")
    if all(d == marks[0][1] for _, d in marks):
        raise ValueError("Include at least one mark at a different distance")
    return marks


def measure(frames, fps, marks, tracker, predict=None):
    """Use every frame for tracking and only labelled windows for scoring."""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Video frame rate is unavailable")
    methods = ["palm", "metric"] if predict else ["palm"]
    samples = [{key: [] for key in methods} for _ in marks]
    counts = [0] * len(marks)
    i = 0
    for frame_index, frame in enumerate(frames):
        t = frame_index / fps
        while i < len(marks) and t > marks[i][0] + WINDOW:
            i += 1
        if i == len(marks):
            break
        start = perf_counter()
        obs = tracker.process(frame, t)
        if t < marks[i][0] - WINDOW:
            continue
        counts[i] += 1
        if not obs.valid:
            continue
        samples[i]["palm"].append((-obs.position[2], 1000 * (perf_counter() - start)))
        if predict:
            distance = palm_depth(predict(frame), obs)
            if distance is not None:
                samples[i]["metric"].append((distance, 1000 * (perf_counter() - start)))

    rows = []
    for method in methods:
        reference = None
        for i, (seconds, expected) in enumerate(marks):
            data = samples[i][method]
            row = dict(method=method, seconds=seconds, expected_m=expected,
                       frames=counts[i], valid=len(data), estimate_m=None,
                       displacement_m=None, abs_error_m=None, jitter95_m=None, median_ms=None)
            rows.append(row)
            if len(data) < 3 or len(data) * 2 < counts[i]:
                continue  # a missing mark must never count as a successful move
            depths, times = np.asarray(data).T
            estimate = np.median(depths)
            row.update(estimate_m=estimate, median_ms=np.median(times),
                       jitter95_m=np.percentile(abs(depths - estimate), 95))
            if i == 0:
                reference = estimate
            if reference is not None:
                delta = estimate - reference
                row.update(displacement_m=delta, abs_error_m=abs(delta - (expected - marks[0][1])))
    return rows


def summary(rows):
    for method in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == method]
        base = group[0]["expected_m"]
        moves = [r for r in group if r["expected_m"] != base]
        valid = [r for r in moves if r["abs_error_m"] is not None]
        hits = sum((r["expected_m"] - base) * r["displacement_m"] > 0 for r in valid)
        error = (f"{100*np.median([r['abs_error_m'] for r in valid]):.2f} cm"
                 if valid else "unavailable (check calibration and timestamps)")
        yield (f"{method} | direction {hits}/{len(moves)} | measured {len(valid)}/{len(moves)} "
               f"| median absolute displacement error {error}")


def read_frames(clip):
    while True:
        ok, frame = clip.read()
        if not ok:
            break
        yield frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--marks", nargs="+", required=True, metavar="SECONDS:METRES")
    parser.add_argument("--out", type=Path, default=Path("depth.csv"))
    parser.add_argument("--metric", action="store_true", help="Also run the Hypersim Small model")
    parser.add_argument("--focal-px", type=float)
    args = parser.parse_args(argv)
    try:
        marks = parse_marks(args.marks)
        if not args.video.is_file() or not HAND_MODEL.is_file():
            raise ValueError(f"Check the local video path and hand model at {HAND_MODEL}")
        if args.out.exists():
            raise ValueError("Choose a new --out path to keep existing results")
        import cv2

        clip = cv2.VideoCapture(str(args.video.resolve()))
        try:
            if not clip.isOpened():
                raise ValueError("Cannot decode this clip")
            with closing(Tracker(str(HAND_MODEL), marks[0][1], args.focal_px)) as tracker:
                rows = measure(read_frames(clip), clip.get(cv2.CAP_PROP_FPS), marks, tracker,
                               load_metric() if args.metric else None)
        finally:
            clip.release()
        with args.out.open("x", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(*summary(rows), str(args.out), sep="\n")
        if any(r["abs_error_m"] is None for r in rows):
            parser.exit(1, "Incomplete measurements. See frames and valid counts in the CSV.\n")
    except (ImportError, ValueError, OSError, RuntimeError) as exc:
        parser.error(f"{exc}. See DEPTH.md for setup and recording instructions")


if __name__ == "__main__":
    main()
