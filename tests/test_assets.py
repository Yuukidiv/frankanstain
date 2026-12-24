"""Test first install, resume and integrity without any external requests."""

import hashlib
import io
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import fetch_assets as assets


XML = b"""<mujoco model="fr3">
  <compiler meshdir="assets"/>
  <asset>
    <mesh file="link0.obj"/>
    <mesh file="collisions/link0.stl"/>
    <mesh file="link0.obj"/>
  </asset>
</mujoco>"""


def response(data):
    stream = io.BytesIO(data)
    stream.headers = {"Content-Length": str(len(data))}
    return stream


class AssetTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.files = {
            assets.HAND_URL: b"hand",
            assets.FR3_URL + "fr3.xml": XML,
            assets.FR3_URL + "LICENSE": b"Apache License",
            assets.FR3_URL + "assets/link0.obj": b"visual",
            assets.FR3_URL + "assets/collisions/link0.stl": b"collision",
        }
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(assets, "HAND_SHA256", hashlib.sha256(b"hand").hexdigest()))
        self.enterContext(patch.object(assets.time, "sleep"))
        self.network = self.enterContext(patch.object(assets, "urlopen"))
        self.network.side_effect = lambda url, timeout: response(self.files[url])

    def test_exact_files_and_offline_cache(self):
        assets.fetch(self.root)
        self.assertCountEqual([c.args[0] for c in self.network.call_args_list], self.files)
        self.assertEqual((self.root / "hand_landmarker.task").read_bytes(), b"hand")
        self.assertEqual((self.root / "franka_fr3" / "fr3.xml").read_bytes(), XML)
        mesh = self.root / "franka_fr3" / "assets" / "collisions" / "link0.stl"
        self.assertEqual(mesh.read_bytes(), b"collision")
        self.network.reset_mock()
        assets.fetch(self.root, offline=True)
        assets.fetch(self.root)
        mesh.write_bytes(b"truncated")
        with self.assertRaises(OSError):
            assets.fetch(self.root, offline=True)
        self.network.assert_not_called()
        assets.fetch(self.root)
        self.assertEqual(self.network.call_count, 1)
        self.assertEqual(mesh.read_bytes(), b"collision")

    def test_failed_install_resumes(self):
        bad_url = assets.FR3_URL + "assets/link0.obj"
        self.files[bad_url] = b""
        with self.assertRaises(OSError):
            assets.fetch(self.root, only="fr3")
        self.assertFalse((self.root / "hand_landmarker.task").exists())
        self.assertFalse((self.root / "franka_fr3" / "assets" / "link0.obj").exists())
        self.files[bad_url] = b"visual"
        self.network.reset_mock()
        assets.fetch(self.root, only="fr3")
        self.assertEqual([c.args[0] for c in self.network.call_args_list], [bad_url])

    def test_retry_and_checksum(self):
        self.network.side_effect = [TimeoutError(), response(b"wrong hash"), response(b"hand")]
        assets.fetch(self.root, only="hand")
        self.assertEqual(self.network.call_count, 3)
        self.assertEqual((self.root / "hand_landmarker.task").read_bytes(), b"hand")

    def test_invalid_mjcf_never_published(self):
        for xml in [b"<html></html>", b"<mujoco/>", b"<broken",
                    XML.replace(b"link0.obj", b"../oops.obj"),
                    XML.replace(b"link0.obj", b"C:/outside.obj"),
                    XML.replace(b'assets"', b'/outside"')]:
            self.files[assets.FR3_URL + "fr3.xml"] = xml
            with self.assertRaises((ValueError, ET.ParseError, OSError)):
                assets.fetch(self.root, only="fr3")
            self.assertFalse((self.root / "franka_fr3" / "fr3.xml").exists())


if __name__ == "__main__":
    unittest.main()
