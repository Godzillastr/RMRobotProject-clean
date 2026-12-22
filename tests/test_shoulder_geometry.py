"""Offline tests of visible-surface localization and guarded approach."""
from types import SimpleNamespace
import unittest

import numpy as np

from modules.massage import shoulder_geometry as geo


class ShoulderGeometryTests(unittest.TestCase):
    def test_fusion_rejects_holes_fluctuation_and_isolated_returns(self):
        values = np.array([[.5, 0., .4, 2.2], [.501, .6, .5, 2.4],
                           [.5, 0., .6, 2.8], [0., 0., .7, 2.3], [.8, .6, .8, 0.]])
        np.testing.assert_allclose(geo._fuse(values[:, None]), [[.501, 0., 0., .85]])

    def test_surface_fit_is_local_and_does_not_use_internal_joint_depth(self):
        x, y = np.mgrid[-.028:.029:.004, -.028:.029:.004].reshape(2, -1)
        height = .007 - 4*x*x - 2*y*y
        for side in (-1, 1):
            anchor = np.array([.14 * side, 0., 0.])
            points = np.c_[x, y, height] + anchor
            point, peak, rms = geo._crest(points, anchor, side)
            dx, dy, dz = point - anchor
            self.assertAlmostEqual(dz, .007 - 4*dx**2 - 2*dy**2)
            self.assertGreater(side * (peak[0] - anchor[0]), 0.)
            self.assertLess(rms, 1e-8)
            with self.assertRaises(ValueError):
                geo._crest(points + [0., 0., .017], anchor, side)

    def test_disconnected_shoulders_are_rejected(self):
        x, y = np.mgrid[-.185:.185:.003, -.04:.04:.003].reshape(2, -1)
        points = np.c_[x, y, np.zeros_like(y)]
        with self.assertRaisesRegex(ValueError, "连续"):
            geo._connected(points[abs(x) > .02], .28)

    def test_shoulder_only_surface_needs_no_points_above_the_shoulder_line(self):
        # A planar patch across both shoulders with no raised head or neck.
        y, x = np.mgrid[:35, :125]
        depth = np.full((10, *x.shape), .5)
        rays = np.c_[(x.ravel()-62)*.006, (y.ravel()-17)*.006, np.ones(x.size)]
        reg = SimpleNamespace(cd=np.eye(4), x=x.ravel(), y=y.ravel(), rays=rays,
                              kd=np.array([[167.,0.,62.],[0.,167.,17.],[0.,0.,1.]]), dd=None)
        camera = np.eye(4)
        camera[2, 3] = -.5
        pair = np.array([[-.14, 0., 0.], [.14, 0., 0.]])
        result = geo.refine(depth, reg, camera, pair, np.eye(3))
        self.assertNotIn("neck_edges_base_m", result)
        self.assertEqual(result["shoulders_base_m"].shape, (2, 3))
        np.testing.assert_allclose(result["shoulders_base_m"][:, 2], 0., atol=1e-8)
        self.assertGreater(len(result["neck_guard_base_m"]), 0)

    def test_depth_guard_is_independent_of_landmarks(self):
        camera = np.eye(4)
        camera[2, 3] = -.5
        K = np.array([[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]])
        def guard(depth):
            return geo._guard(.28, np.full((100, 100), depth), camera, K, None)
        self.assertEqual(len(guard(2.)[0]), 0)
        self.assertEqual(set(guard(.6)[1]), {1, 3})
        self.assertEqual(set(guard(0.)[1]), {2})
        self.assertEqual(set(guard(.4)[1]), {3})

    def test_guard_includes_distal_thumb_and_last_pose(self):
        import massage_bench as bench
        import massage_thumb as thumb
        import mujoco as mj
        model = bench.hw.load_model()
        data = mj.MjData(model)
        mj.mj_fwdPosition(model, data)
        gid = next(g for g, b in enumerate(model.geom_bodyid)
                   if model.body(b).name == "right_thumb_link_4" and model.geom_contype[g])
        point = data.geom_xpos[gid].copy()
        frame = dict(neck_guard_base_m=point[None], R_base_surface=np.eye(3))
        plant = SimpleNamespace(model=model, data=data, history=[(data.qpos.copy(),)])
        with self.assertRaisesRegex(thumb.EarlyFingerContact, "第 1 帧"):
            thumb.check_neck_path(plant, frame, dict(cloud_inflation_mm=10.), 0., start=1)

    def test_previews_must_cover_both_heights(self):
        import massage_thumb as thumb
        for checks in ([], [True], [True, False]):
            with self.assertRaisesRegex(RuntimeError, "肩部区域"):
                thumb.verify_neck_search(dict(checked_heights_mm=[0., 12.], checked_neck=checks))
        thumb.verify_neck_search(dict(checked_heights_mm=[0., 12.], checked_neck=[True, True]))
