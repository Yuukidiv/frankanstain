"""Launch frankanstain on a simulator, never on a physical robot."""
import argparse
import os
import sys
from pathlib import Path

# Avoid spawning a thread pool for the tiny 6x6 IK solve.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from .session import Session, build_sim


def main():
    parser = argparse.ArgumentParser(prog="python -m frankanstain", description=__doc__)
    parser.add_argument("--backend", choices=("auto","kinematic","mujoco"), default="auto")
    parser.add_argument("--native", action="store_true", help="Also open the native MuJoCo mesh viewer")
    parser.add_argument("--mode", choices=("demo","manual","camera"), default="demo")
    parser.add_argument("--camera", type=int, default=0, help="Local camera index")
    parser.add_argument("--camera-map", choices=("mirror", "table"), default="mirror",
                        help="Raise your palm to lift the tool (mirror) or move it along Y (table)")
    parser.add_argument("--diagnose", action="store_true", help="Start camera mode and save a 15-second timing summary in runs/")
    parser.add_argument("--distance", type=float, default=.5, help="Palm calibration range in metres")
    parser.add_argument("--focal-px", type=float, help="Calibrated focal length at camera resolution")
    parser.add_argument("--gain", nargs=3, type=float, default=(.5,.5,.5), metavar=("X","Y","Z"))
    parser.add_argument("--rotation-gain", type=float, default=.85)
    parser.add_argument("--log", type=Path, help="Save telemetry to a new CSV file")
    parser.add_argument("--verify", action="store_true", help="Run the full scripted demo headlessly")
    parser.add_argument("--export", type=Path, help="Save a demo GIF, CSV and path plot into a new directory")
    args = parser.parse_args()
    if args.distance <= 0 or (args.focal_px is not None and args.focal_px <= 0):
        parser.error("Distance and focal length must be positive")
    if args.log and args.log.exists():
        parser.error(f"{args.log} already exists. Choose a new telemetry file.")
    try:
        sim = build_sim("mujoco" if args.native else args.backend)
        if args.verify or args.export:
            from .validate import verify
            return verify(sim, args.export, args.log)
        from .app import run
        mode = "camera" if args.diagnose else args.mode
        s = Session(sim, mode, args.camera, args.distance, args.focal_px, args.gain,
                    args.rotation_gain, camera_map=args.camera_map)
        run(s, args.log, args.native, args.diagnose)
    except (ValueError, ImportError, OSError, RuntimeError) as exc:
        print(f"frankanstain: {exc}",file=sys.stderr)
        print("Run setup.cmd for full support or try --backend kinematic for offline use.",file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
