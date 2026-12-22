"""Offline tests for the notebook boundary. Never open real devices."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "workflow/rm65_gaia/massage/rm65_gaia_massage_compliant_mediapipe.ipynb"
POSE = (-64.985, 98.191, -102.473, 138.617, 109.669, 0.545)


class TestSession(unittest.TestCase):
    def cell(self, name):
        if not NOTEBOOK.exists():
            self.skipTest("本地实验 Notebook 未安装")
        return next("".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"] if c["id"] == name)

    def test_return_cell_without_session_never_moves_to_fallback(self):
        bench = Mock()
        bench.initialize_hand.return_value = dict(hand_joint=np.zeros(16))
        with patch.dict("sys.modules", massage_bench=bench), patch("importlib.reload", lambda m: m):
            with self.assertRaisesRegex(RuntimeError, "第 1"):
                exec(self.cell("return-photo-pose"), {"ROOT": ROOT})
        bench.move_to_photo_pose.assert_not_called()
        bench.initialize_hand.assert_not_called()

    def session(self, pose=POSE):
        from modules.massage.mediapipe_session import MassageConfig, MassageSession
        root = Path(self.enterContext(TemporaryDirectory()))
        return MassageSession(root, MassageConfig(session="test", window=(1, 4), photo_joint_deg=pose))

    def test_return_requires_initialized_arm_and_same_pose(self):
        task = self.session()
        with patch("modules.massage.mediapipe_session.bench") as bench:
            bench.hw.HAND_ZERO_TOLERANCE = .02
            bench.initialize_arm.return_value = dict(arm_enabled=True, arm_joint=np.radians(POSE))
            bench.move_to_photo_pose.return_value = np.radians(POSE)
            bench.initialize_hand.return_value = dict(hand_enabled=16, hand_joint=np.zeros(16))
            with self.assertRaisesRegex(RuntimeError, "6.2"):
                task.return_to_photo()
            bench.move_to_photo_pose.assert_not_called()
            ns = {"task": task}
            exec(self.cell("mp-init-arm"), ns)
            self.assertEqual(bench.initialize_arm.call_args.kwargs["arm_joint_deg"], POSE)
            task.ready = True
            exec(self.cell("return-photo-pose"), ns)
            bench.move_to_photo_pose.assert_called_once_with(task.robot, POSE)
            self.assertFalse(task.ready)
            self.assertEqual(bench.initialize_hand.call_count, 1)

    def test_return_rejects_a_different_target_after_initialization(self):
        task = self.session()
        with patch("modules.massage.mediapipe_session.bench") as bench:
            bench.initialize_arm.return_value = dict(arm_enabled=True, arm_joint=np.radians(POSE))
            task.initialize_arm()
            task.config = replace(task.config, photo_joint_deg=(0.,)*6)
            with self.assertRaisesRegex(RuntimeError, "拍照位"):
                task.return_to_photo()
            bench.move_to_photo_pose.assert_not_called()
            bench.initialize_hand.assert_not_called()

    def test_failed_arm_init_cannot_select_historical_localization(self):
        task = self.session()
        with patch("modules.massage.mediapipe_session.bench.initialize_arm", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                task.initialize_arm()
        self.assertIsNotNone(task.arm_state)
        with self.assertRaisesRegex(RuntimeError, "6.2"):
            task.check_wrist_sensor()

    def test_no_pose_means_no_move_and_no_return_target(self):
        task = self.session(None)
        with patch("modules.massage.mediapipe_session.bench") as bench:
            bench.initialize_arm.return_value = dict(arm_enabled=True)
            task.initialize_arm()
            self.assertFalse(bench.initialize_arm.call_args.kwargs["move_arm_to_pose"])
            with self.assertRaisesRegex(RuntimeError, "拍照位"):
                task.return_to_photo()
            bench.move_to_photo_pose.assert_not_called()
            bench.initialize_hand.assert_not_called()

    def test_failed_retracking_invalidates_old_review_and_motion(self):
        task = self.session()
        task.live_preview = object()
        task.motion_path.touch()
        with self.assertRaises((RuntimeError, FileNotFoundError)):
            task.track()
        self.assertIsNone(task.live_preview)
        with self.assertRaisesRegex(RuntimeError, "第 6"):
            task.prepare()
        with patch("scripts.compliant_worker.execute_in_process") as launch:
            with self.assertRaisesRegex(RuntimeError, "第 7"):
                task.execute()
            launch.assert_not_called()
