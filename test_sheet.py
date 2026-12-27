"""Tests for the contact sheet (Belle Dec 27 2026: 15-30 frames in one picture).
Run: py -3.12 -m unittest test_sheet -v
The real-video test needs a local clip in VIDEO_SHEET_SAMPLE (skipped without it)."""
import os
import tempfile
import unittest
from pathlib import Path

import mcp_remote as m


class Clamp(unittest.TestCase):
    def test_default_is_30(self):
        self.assertEqual(m.clamp_frames(None), 30)

    def test_floor_15(self):
        self.assertEqual(m.clamp_frames(5), 15)

    def test_ceiling_30(self):
        self.assertEqual(m.clamp_frames(50), 30)

    def test_in_range_kept(self):
        self.assertEqual(m.clamp_frames(20), 20)

    def test_junk_gives_default(self):
        self.assertEqual(m.clamp_frames("lots"), 30)


class Times(unittest.TestCase):
    def test_one_second_clip_has_15_different_times(self):
        t = m.sample_times(1.0, 15)
        self.assertEqual(len(set(round(x, 3) for x in t)), 15)
        self.assertLess(max(t), 1.0 - 0.1)

    def test_tiny_clip_still_spread(self):
        t = m.sample_times(0.1, 15)
        self.assertEqual(len(set(round(x, 4) for x in t)), 15)
        self.assertLess(max(t), 0.1)


@unittest.skipUnless(os.environ.get("VIDEO_SHEET_SAMPLE"), "set VIDEO_SHEET_SAMPLE to a local clip")
class RealVideo(unittest.TestCase):
    def test_one_sheet_30_frames(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            b64, n = m.contact_sheet(os.environ["VIDEO_SHEET_SAMPLE"], td, 30)
            self.assertEqual(n, 30)
            import base64, io
            im = Image.open(io.BytesIO(base64.b64decode(b64)))
            w, h = im.size
            self.assertEqual(w, 6 * 320)          # 6 columns of 320px
            self.assertGreater(h, 4 * 100)        # 5 rows of tiles
            self.assertEqual(im.format, "JPEG")

    def test_one_second_clip_keeps_its_frames(self):
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            clip = str(Path(td) / "short.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-i", os.environ["VIDEO_SHEET_SAMPLE"], "-t", "1",
                            "-y", clip], check=True, capture_output=True, stdin=subprocess.DEVNULL)
            _, n = m.contact_sheet(clip, td, 15)
            self.assertEqual(n, 15)

    def test_unreadable_video_is_a_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.mp4"
            bad.write_bytes(b"not a video")
            with self.assertRaises(RuntimeError):
                m.contact_sheet(str(bad), td, 30)


if __name__ == "__main__":
    unittest.main()
