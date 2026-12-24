"""Download the pinned MediaPipe hand model and the meshes used by the FR3 MJCF."""

import argparse
import hashlib
import json
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from urllib.request import urlopen


ASSETS = Path(__file__).resolve().parent / "assets"
HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task")
HAND_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
REVISION = "469893211c41d5da9c314f5ab58059fa17c8e360"
FR3_URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REVISION}/franka_fr3/"


def mesh_paths(xml):
    """Resolve the FR3 compiler meshdir and deduplicate its visual and collision meshes."""
    root = ET.fromstring(xml)
    if root.tag != "mujoco":
        raise ValueError("Invalid FR3 XML")
    compiler = root.find("compiler")
    attrs = compiler.attrib if compiler is not None else {}
    directory = attrs.get("meshdir", attrs.get("assetdir", ""))
    meshes = set()
    for mesh in root.findall("./asset/mesh[@file]"):
        path = PurePosixPath(directory, mesh.attrib["file"])
        if (path.is_absolute() or ".." in path.parts or path.suffix.lower() not in {".obj", ".stl"}
                or not re.fullmatch(r"[a-zA-Z0-9._/-]+", path.as_posix())):
            raise ValueError(f"Unexpected mesh path {path}")
        meshes.add(path.as_posix())
    if not meshes:
        raise ValueError("Missing FR3 meshes")
    return sorted(meshes)


def _download(url, expected=None):
    print("Downloading", url.rsplit("/", 1)[-1], flush=True)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                data = response.read()
                length = response.headers.get("Content-Length")
                if not data or (length is not None and len(data) != int(length)):
                    raise ValueError("Incomplete download")
                if data.lstrip().lower().startswith((b"<html", b"<!doctype", b"version https://git-lfs")):
                    raise ValueError("Expected a model file")
                if expected and hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("SHA-256 mismatch")
                return data
        except (OSError, HTTPException, ValueError) as exc:
            if attempt == 2:
                raise OSError(f"Could not download {url} ({exc})") from exc
            time.sleep(2**attempt)


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fetch(root=ASSETS, *, only=None, offline=False):
    """Hash each cached file. Keep completed downloads across interrupted installs."""
    root = Path(root)
    manifest = root / "checksums.json"
    hashes = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}

    def get(relative, url, expected=None):
        path = root / relative
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Asset outside cache: {relative}")
        digest = expected or hashes.get(url)
        if path.is_file() and digest:
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() == digest:
                return data
        if offline:
            raise OSError(f"Missing or invalid asset {path}")
        data = _download(url, expected)
        if path.name == "fr3.xml":
            mesh_paths(data)  # validate before caching
        _save(path, data)
        hashes[url] = hashlib.sha256(data).hexdigest()
        _save(manifest, json.dumps(hashes, indent=2, sort_keys=True).encode())
        return data

    if only != "fr3":
        get("hand_landmarker.task", HAND_URL, HAND_SHA256)
    if only != "hand":
        model = Path("franka_fr3")
        xml = get(model / "fr3.xml", FR3_URL + "fr3.xml")
        for name in ["LICENSE", *mesh_paths(xml)]:
            get(model / name, FR3_URL + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("hand", "fr3"), help="Fetch one model instead of both")
    parser.add_argument("--offline", action="store_true", help="Check cache without downloading")
    args = parser.parse_args()
    try:
        fetch(only=args.only, offline=args.offline)
    except (OSError, ValueError, ET.ParseError) as exc:
        parser.exit(1, f"{exc}\nRun python fetch_assets.py with internet access to resume.\n")
    print("Assets ready in", ASSETS)


if __name__ == "__main__":
    main()
