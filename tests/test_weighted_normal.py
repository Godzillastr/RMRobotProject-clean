import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from modules.massage import localize


class TestWeightedNormal(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cycle = self.root / "cycle_2d.npz"
        self.pressure = self.root / "demo_pressure.npz"

    def weights(self, enabled=True):
        from modules.massage.weighted_normal import demo_weights
        return demo_weights(self.root, self.cycle, enabled, (.5, 1, 1, 1, 5))[0]

    def test_fixed_weights_and_invalid_pressure(self):
        expected = np.array([10, 2, 2, 2, 1]) / 17
        np.testing.assert_allclose(self.weights(), expected)
        for bad in (np.zeros(5), np.ones(4), [1, 1, np.nan, 0, 0], [-1, 2, 3, 4, 5]):
            np.savez(self.pressure, finger_force_n=bad)
            np.testing.assert_allclose(self.weights(), expected)

    def test_pressure_order_and_switch(self):
        np.savez(self.pressure, finger_force_n=[[1,2,0,0,1], [1,0,0,0,5]])
        np.testing.assert_allclose(self.weights(), [.2,.2,0,0,.6])
        np.testing.assert_allclose(self.weights(False), np.array([10,2,2,2,1])/17)

    def test_only_synchronized_demo_glove(self):
        np.savez(self.cycle, session=self.root.name, bounds_s=[2., 3.])
        (self.root / "camera_A.csv").write_text("sdk_system_us\n10000000\n")
        glove = self.root / "glove_raw.jsonl"
        with glove.open("w") as out:
            for i in range(81):
                values = np.full((5, 9), 400)
                if 40 <= i <= 60:
                    values[0, :2] += 300
                    values[2, :2] += 100
                elif i > 60:
                    values[4] += 900
                print(json.dumps(dict(received_unix_ns=10_000_000_000+i*50_000_000,
                                      data=dict(adc=values.ravel().tolist()))), file=out)
        np.testing.assert_allclose(self.weights(), [.75,0,.25,0,0])
        np.savez(self.cycle, session=self.root.name, bounds_s=[12., 13.])
        np.testing.assert_allclose(self.weights(), np.array([10,2,2,2,1])/17)

    def test_five_normals_preserve_fixture_and_full_control_tilt(self):
        path = self.root / "located_motion.npz"
        x,y = np.meshgrid(np.linspace(-.02,.02,11), np.linspace(-.02,.02,11))
        points = np.column_stack((x.ravel(), y.ravel(), 0*x.ravel()))
        side = points.copy()
        side[:,1] *= .6
        side[:,2] = -.8 * points[:,1]
        side[:,0] += .12
        hand = np.zeros((2,21,3))
        hand[:,0,2] = .2
        hand[:,4,0] = .12
        np.savez(path, cloud=np.vstack([points, side]), hand_base_m=hand,
                 shoulders_base_m=[[0,0,0],[.3,0,0]], T_base_shoulder=np.eye(4))
        original = localize.estimate_surface_frame(path)
        def estimate(w):
            return localize.estimate_surface_frame(path, finger_weights=w)
        frame = estimate([5,1,1,1,.5])
        self.assertTrue(frame["used_cloud"])
        np.testing.assert_allclose(frame["R_base_surface"], original["R_base_task"])
        np.testing.assert_allclose(frame["surface_point_base"], original["surface_point_base"])
        np.testing.assert_allclose(frame["normal_base"], np.array([0,4,6.5])/np.sqrt(58.25), atol=1e-10)
        thumb = estimate([1,0,0,0,0])
        np.testing.assert_allclose(thumb["normal_base"], [0,.8,.6], atol=1e-10)
        np.testing.assert_allclose(thumb["R_base_task"][:,2], thumb["normal_base"], atol=1e-10)
        self.assertAlmostEqual(thumb["tilt_deg"], 53.130102354)
        self.assertEqual(thumb["tilt_deg"], thumb["raw_tilt_deg"])

        # A steep central patch must also reach the weighted estimator in MediaPipe.
        np.savez(path, cloud=side, hand_base_m=hand,
                 shoulders_base_m=[[0,0,0],[.3,0,0]], T_base_shoulder=np.eye(4))
        self.assertFalse(localize.estimate_surface_frame(path)["used_cloud"])
        steep = localize.estimate_surface_frame(path, max_tilt_deg=None, finger_weights=[1,0,0,0,0])
        self.assertTrue(steep["used_cloud"])
        np.testing.assert_allclose(steep["normal_base"], [0,.8,.6], atol=1e-10)
        hand[:,4,0] = .2
        np.savez(path, cloud=points, hand_base_m=hand,
                 shoulders_base_m=[[0,0,0],[.3,0,0]], T_base_shoulder=np.eye(4))
        self.assertFalse(estimate([1,0,0,0,0])["used_cloud"])
