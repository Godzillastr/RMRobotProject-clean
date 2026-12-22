"""Exercise the comparison exporter without a robot or an RGB-D camera."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import shutil
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts import compare_shoulder_geometry as view


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "observation_20261219_232829_test.npz"
        rgb = np.zeros((12, 360, 640, 3), np.uint8)
        rgb[..., 2] = np.arange(12)[:, None, None]
        np.savez(self.path, color=rgb, depth_m=rgb[..., 2].astype(float),
                 T_base_tcp=np.eye(4), joint=np.zeros(6), info="{}")

    def test_progressive_uses_matching_prefixes_only(self):
        def inspect(source, calibration):
            with np.load(source) as a:
                rgb = a["color"][:, 0, 0, 2]
                np.testing.assert_array_equal(rgb, np.arange(len(rgb)))
                np.testing.assert_array_equal(rgb, a["depth_m"][:, 0, 0])
                return len(rgb), ""
        with patch.object(view, "estimate", side_effect=inspect):
            rows = list(view.windows(self.path, None, True))
        self.assertEqual([r[0] for r in rows], [10, 11, 12])
        for used, count, frames, estimate, _ in rows:
            self.assertEqual((count, len(frames), estimate), (12, 1, used))
            self.assertEqual(frames[0, 0, 0, 2], used-1)

    def test_failed_refinement_does_not_report_zero_displacement(self):
        baseline = dict(shoulders_base_m=np.ones((2, 3)), count=10)
        with patch.object(view.localize, "locate", side_effect=[ValueError("缺测"), baseline]):
            loc, error = view.estimate(self.path, None)
        self.assertEqual(error, "缺测")
        values = view.measures(loc, error)
        self.assertEqual(values["reference_old_x_mm"], 1000.)
        self.assertNotIn("target_shift_mm", values)
        self.assertNotIn("target_new_x_mm", values)

    @unittest.skipUnless(Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").exists(),
                         "requires Noto Sans CJK")
    def test_both_estimates_share_the_main_rgb_view(self):
        rough = np.array([[-.125, .01, .5], [.125, .01, .5]])
        loc = dict(rough_shoulders_base_m=rough, shoulders_base_m=rough+[0., -.01, 0.],
                   count=12, K=np.array([[320., 0., 320.], [0., 320., 180.], [0., 0., 1.]]),
                   T_base_camera=np.eye(4), D=np.zeros(5))
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        args = dict(name="sample", group=1, groups=1, index=12, count=12, used=12, progressive=False)
        with patch.object(view, "crop", wraps=view.crop) as crops:
            image = np.asarray(view.render(frame, loc, "", **args))
        self.assertEqual(crops.call_count, 3)  # one shared view and two close-ups
        # Both lines must traverse the centre of that same view. The known
        # 6.4 px vertical displacement scales by 1536 / (160 * 1.96).
        band = image[250:400, 620:980]
        masks = [np.all(band == tuple(bytes.fromhex(c[1:])), axis=2) for c in (view.GOLD, view.TEAL)]
        gold, teal = masks
        self.assertTrue(0 < gold.any(axis=0).sum() < 360)
        self.assertTrue(teal.any(axis=0).all())
        shift = np.where(gold)[0].mean() - np.where(teal)[0].mean()
        self.assertAlmostEqual(shift, 6.4 * 1536 / (160 * 1.96), delta=1.)
        baseline = np.asarray(view.render(frame, loc, "缺测", **args))[250:400, 620:980]
        self.assertFalse(np.all(baseline == tuple(bytes.fromhex(view.TEAL[1:])), axis=2).any())

    @unittest.skipUnless(shutil.which("ffmpeg") and Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").exists(),
                         "requires ffmpeg and Noto Sans CJK")
    def test_export_video_and_signed_base_coordinates(self):
        output = self.path.with_suffix(".mp4")
        rough = np.array([[-.125, .01, .5], [.125, .01, .5]])
        loc = dict(rough_shoulders_base_m=rough, shoulders_base_m=rough+[.003, -.004, 0.],
                   count=12, K=np.array([[320., 0., 320.], [0., 320., 180.], [0., 0., 1.]]),
                   T_base_camera=np.eye(4), D=np.zeros(5),
                   cloud=rough)
        with patch.object(view, "estimate", return_value=(loc, "")) as estimate:
            view.export([self.path], None, output, 5, False)
        estimate.assert_called_once()
        with output.with_suffix(".csv").open(encoding="utf-8-sig") as f:
            row, = csv.DictReader(f)
        self.assertEqual(float(row["target_shift_mm"]), 5.)
        self.assertEqual(float(row["reference_delta_y_mm"]), -4.)
        cap = cv2.VideoCapture(str(output))
        try:
            self.assertEqual(sum(1 for _ in iter(cap.grab, False)), 12)
        finally:
            cap.release()
