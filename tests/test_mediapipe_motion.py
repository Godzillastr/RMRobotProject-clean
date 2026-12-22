"""Offline regression tests. No camera, glove, arm or notebook kernel required."""

from dataclasses import replace
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from modules.massage import mediapipe_session as workflow
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import numpy as np

from modules.massage import mediapipe_motion as mp_motion


class TestMediaPipeMotion(unittest.TestCase):
    def test_timestamp_matching(self):
        a = np.array([0, 33000, 66000, 99000, 132000])
        b = np.array([39200, 70100, 76000, 169000])
        ia, ib = mp_motion.paired_frames(a, b)
        np.testing.assert_array_equal(ia, [1, 2])
        np.testing.assert_array_equal(ib, [0, 1])
        with self.assertRaises(ValueError):
            mp_motion.paired_frames(a, b[::-1])
        with self.assertRaises(ValueError):
            mp_motion.paired_frames(a, b + 300000)

    def test_dual_views_keep_phase_and_drop_gaps(self):
        t = np.arange(121) / 30
        tracks = dict(
            session="test",
            time_s=t,
            B_minus_A_ms=np.zeros_like(t),
            thumb_peaks_pair_index=np.arange(0, 121, 30),
        )
        for cam, offset in (("A", 0.0), ("B", 2.0)):
            p = np.zeros((len(t), 21, 2))
            p[:, :, 0] = offset + np.cos(t[:, None] * 2 * np.pi)
            tracks[cam + "_right_shoulder_uv"] = p
            tracks[cam + "_right_shoulder_delta_px"] = p * 200
        tracks["B_right_shoulder_uv"][15] = np.nan
        result = mp_motion.cycle(tracks)
        self.assertEqual(result["B_n_valid"][24], 3)
        self.assertEqual(result["period_s"], 1.0)
        np.testing.assert_allclose(result["shoulder_uv"][24, :5, 0], -1)
        np.testing.assert_allclose(result["shoulder_uv"][24, 5:, 0], 1)
        tracks["B_right_shoulder_uv"][45] = np.nan
        with self.assertRaises(ValueError):
            mp_motion.cycle(tracks)

    def test_static_hand_does_not_replay_old_motion(self):
        hand = np.zeros((21, 3))
        for j in range(5):
            hand[1 + j * 4 : 5 + j * 4, :2] = np.c_[
                np.arange(1, 5) * 0.02, np.full(4, 0.02 * j)
            ]
        ref = dict(
            session="old",
            points_shoulder_m=np.stack([hand - 0.01, hand, hand + 0.01]),
            shoulder_span_m=0.27,
            R_shoulder_wrist=np.tile(np.eye(3), (3, 1, 1)),
            R_wrist_bones=np.tile(np.eye(3), (3, 15, 1, 1)),
        )
        phase = np.arange(48) / 48
        template = dict(
            session="new",
            period_s=0.94,
            bounds_s=np.arange(4) * 0.94,
            phase=phase,
            shoulder_uv=np.zeros((48, 21, 2)),
        )
        skill = mp_motion.reconstruct(template, ref)
        self.assertFalse(skill["metric_shoulder_relative_3d"])
        self.assertEqual(skill["reference_index"], 1)
        self.assertEqual(skill["session"], "new")
        np.testing.assert_allclose(
            skill["points_shoulder_m"], np.tile(hand, (48, 1, 1))
        )
        template["shoulder_uv"][:, 4, 1] = 0.01 * np.cos(phase * 2 * np.pi)
        moved = mp_motion.reconstruct(template, ref)
        xyz = moved["points_shoulder_m"]
        self.assertGreater(np.ptp(xyz[:, 4, 2]), 0.002)
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(xyz[:, 1:5], axis=1), axis=-1), 0.02
        )
        np.testing.assert_allclose(
            np.linalg.det(moved["R_wrist_bones"]), 1.0, atol=1e-8
        )
        np.testing.assert_allclose(
            moved["T_shoulder_distal"][:, :, :3, 3], xyz[:, 4::4]
        )

    def test_limits_and_cycle_seam(self):
        addr = np.arange(22)
        model = SimpleNamespace(
            jnt_qposadr=addr, jnt_range=np.tile([-1.0, 1.0], (22, 1))
        )
        d = dict(phase=np.arange(48) / 48, q_rad=np.zeros((48, 22)))
        mp_motion.check_motion(d, model, addr)
        for x in [2.0, np.nan]:
            d["q_rad"][0, 0] = x
            with self.assertRaises(ValueError):
                mp_motion.check_motion(d, model, addr)
        d["q_rad"][:, 0] = d["phase"]
        with self.assertRaises(ValueError):
            mp_motion.check_motion(d, model, addr)


    def session(self, root=None, *, pose=None):
        if root is None:
            root = Path(self.enterContext(TemporaryDirectory()))
        config = workflow.MassageConfig(session="demo", window=(0, 1), photo_joint_deg=pose,
            robot_host="test", hover_offset_shoulder_mm=(30.,-30.,120.98), cloud_inflation_mm=10.)
        task = workflow.MassageSession(root, config)
        task.motion_path.touch()
        task.motion_digest = workflow.bench.digest(task.motion_path)
        task.hand_eye = root / "eye.json"
        task.hand_eye.touch()
        return task

    def devices(self, task):
        bench = self.enterContext(patch.object(workflow, "bench"))
        bench.hw.HAND_ZERO_TOLERANCE = np.deg2rad(2.)
        bench.initialize_hand.return_value = dict(hand_enabled=16, hand_joint=np.zeros(16))
        task.arm_state = {"arm_enabled": True}
        task.ready = True
        return bench

    def test_software_home_enables_and_opens_without_mechanical_zero(self):

        task = self.session()
        bench = self.devices(task)
        task.live_preview = preview = object()
        task.home_hand("软件回零")
        bench.initialize_hand.assert_called_once_with(
            task.robot, hand_home=False, hand_enable=True, hand_zero_open=True, confirm=None)
        self.assertFalse(task.ready)
        self.assertIs(task.live_preview, preview)
        ft = Mock()
        ft.KunweiForceSensor.return_value.read.return_value = np.zeros(6)
        with patch("modules.forcesensor.KunweiForceSensor", ft.KunweiForceSensor):
            task.check_wrist_sensor()
        self.assertTrue(task.ready)
        task.enable_hand()
        bench.initialize_hand.assert_called_with(
            task.robot, hand_home=False, hand_enable=True, hand_zero_open=False, confirm=None)
        self.assertFalse(task.ready)

    def test_invalid_or_failed_hand_home_blocks_stale_ready_state(self):
        for mode, enabled, joints in (
            ("unknown", 16, np.zeros(16)), ("软件回零", 15, np.zeros(16)),
            ("软件回零", 16, np.zeros(15)), ("软件回零", 16, np.full(16, np.nan)),
            ("软件回零", 16, np.full(16, .2)),
        ):
            with self.subTest(mode=mode, enabled=enabled, joints=joints):

                task = self.session()
                bench = self.devices(task)
                bench.initialize_hand.return_value = dict(hand_enabled=enabled, hand_joint=joints)
                task.home_state = task.hand_state = {}
                with self.assertRaises(ValueError if mode == "unknown" else RuntimeError):
                    task.home_hand(mode)
                self.assertFalse(task.ready)
                self.assertIsNone(task.home_state)
                self.assertIsNone(task.hand_state)
                with self.assertRaisesRegex(RuntimeError, "6.2"):
                    task.enable_hand()
                with self.assertRaisesRegex(RuntimeError, "6.2"):
                    task.check_wrist_sensor()
                if mode == "unknown":
                    bench.initialize_hand.assert_not_called()
                else:
                    bench.initialize_hand.assert_called_once()

    def test_live_actions_require_device_results_and_current_preview(self):

        task = self.session()
        with self.assertRaisesRegex(RuntimeError, "6.2"):
            task.check_wrist_sensor()
        with self.assertRaisesRegex(RuntimeError, "自检"):
            task.review_live_plan()
        task.ready = True
        with patch("scripts.compliant_worker.execute_in_process") as launch:
            with self.assertRaisesRegex(RuntimeError, "第 7"):
                task.execute()
            launch.assert_not_called()

    def test_reuse_checked_plan_after_stop_and_reinitialization(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, plan, sim = (root / name for name in ("located.npz", "plan.npz", "sim.npz"))
            np.savez(source, observed=True)
            np.savez(plan, start=np.zeros(22), live_start=True, palmar=False, source_sha="observed", thumb_target_m=np.zeros(3),
                     hover_offset_shoulder_m=[.03,-.03,.12098], hover_offset_base_m=[.03,-.03,.12098],
                     T_base_shoulder=np.eye(4), descend_speed_scale=.5, thumb_lift_deg=10.,
                     wrist_yaw_deg=-5., finger_clearance_mm=10., cloud_inflation_mm=10., precontact_m=.016)
            np.savez(sim, checked_neck=[True, True], checked_heights_mm=[12., 0.], checked_gaps_mm=[10.5, 14.], checked_cloud_mm=[10.,10.], precontact_m=.016,
                     thumb_lift_deg=10., wrist_yaw_deg=-5., ok=True, normal_base=[0.,0.,1.], back_triggered=True,
                     thumb_passed=True, thumb_closed_passed=True, thumb_target_m=np.zeros(3))
            localize = Mock()
            localize.save_cycle.return_value = source
            localize.estimate_surface_frame.return_value = {"used_cloud": True, "normal_base": np.array([0.,0.,1.])}
            cm = Mock(DEFAULT_GRAVITY_CAL=root / "cal.json")
            launch = self.enterContext(patch("scripts.compliant_worker.execute_in_process"))
            cm.execute_compliant.side_effect = AssertionError("controller ran inside the notebook")
            launch.return_value = root / "log"
            def digest(p):
                return "observed" if p == source else p.read_bytes()
            for name in ("motion.npz", "eye.json", "cal.json"):
                (root / name).touch()

            task = self.session(root)
            task.ready = True
            task.video = root
            task.localize = localize
            task.normal_weights = lambda: np.ones(5)/5
            task.show_sim = Mock()
            task.preview = Mock()
            task.verify_sim = Mock()
            task.live_plan, task.live_sim, task.live_source = plan, sim, source
            task.snapshot = root / "snapshot.npz"
            bench = self.enterContext(patch.object(workflow, "bench", SimpleNamespace(digest=digest, check_photo_pose=Mock())))
            self.enterContext(patch.object(workflow, "cm", cm))
            np.savez(task.snapshot, joint=np.zeros(6))
            task.review_live_plan()
            launch.assert_not_called()
            valid = task.live_preview
            bench.check_photo_pose.side_effect = ValueError("拍照后机械臂已移动")
            with self.assertRaisesRegex(ValueError, "拍照后"):
                task.review_live_plan()
            self.assertIsNone(task.live_preview)
            bench.check_photo_pose.side_effect = None
            task.live_preview = valid
            # A previously accepted straight-in plan must not start in the new workflow.
            with np.load(plan) as saved:
                attrs = dict(saved)
            for field, bad_value in (("descend_speed_scale", 1.), ("wrist_yaw_deg", -4.),
                                     ("thumb_lift_deg", None), ("finger_clearance_mm", 2.)):
                stale = dict(attrs)
                if bad_value is None:
                    del stale[field]
                else:
                    stale[field] = bad_value
                np.savez(plan, **stale)
                task.live_preview = (valid[0], {**valid[1], plan:digest(plan)})
                with self.assertRaisesRegex(RuntimeError, "姿态|间隙|下降速度"):
                    task.execute()
                launch.assert_not_called()
            del attrs["hover_offset_shoulder_m"]
            np.savez(plan, **attrs)
            task.live_preview = (valid[0], {**valid[1], plan:digest(plan)})
            with self.assertRaisesRegex(RuntimeError, "悬停"):
                task.execute()
            launch.assert_not_called()
            plan.write_bytes(valid[1][plan])
            task.live_preview = valid
            task.config = replace(task.config, photo_joint_deg=(0.,)*6)
            with self.assertRaisesRegex(RuntimeError, "参数"):
                task.execute()
            task.config = replace(task.config, photo_joint_deg=None)
            task.config = replace(task.config, use_demo_pressure=False)
            with self.assertRaisesRegex(RuntimeError, "参数"):
                task.execute()
            task.config = replace(task.config, use_demo_pressure=True)
            np.savez(root / "demo_pressure.npz", finger_force_n=[1,1,1,1,1])
            with self.assertRaisesRegex(RuntimeError, "参数"):
                task.execute()
            (root / "demo_pressure.npz").unlink()
            localize.estimate_surface_frame.return_value["normal_base"] = [0.,1.,0.]
            with self.assertRaisesRegex(RuntimeError, "法向"):
                task.execute()
            task.config = replace(task.config, repeats=4)
            with self.assertRaisesRegex(RuntimeError, "参数"):
                task.execute()
            task.config = replace(task.config, repeats=3)
            localize.estimate_surface_frame.return_value = {"used_cloud": False}
            with self.assertRaisesRegex(RuntimeError, "点云"):
                task.execute()
            localize.estimate_surface_frame.return_value = {"used_cloud": True, "normal_base": np.array([0.,0.,1.])}
            launch.assert_not_called()
            self.assertIs(task.live_preview, valid)
            # Neither a completed run nor an aborted one consumes a checked plan.
            task.execute()
            self.assertEqual(task.run, root / "log")
            self.assertIs(task.live_preview, valid)
            launch.side_effect = RuntimeError("servo interrupted")
            with self.assertRaisesRegex(RuntimeError, "servo interrupted"):
                task.execute()
            self.assertIs(task.live_preview, valid)
            self.assertIsNone(task.run)
            launch.side_effect = None

            # Returning to the original start only requires refreshing the wrist check.
            bench.initialize_arm = Mock(return_value={"arm_enabled": True})
            bench.initialize_hand = Mock(return_value=dict(hand_enabled=16, hand_joint=np.zeros(16)))
            bench.hw = SimpleNamespace(HAND_ZERO_TOLERANCE=.02)
            ft = Mock()
            ft.KunweiForceSensor.return_value.read.return_value = np.zeros(6)
            with patch("modules.forcesensor.KunweiForceSensor", ft.KunweiForceSensor):
                for step in (task.initialize_arm, lambda: task.home_hand("机械回零"), task.enable_hand, task.check_wrist_sensor, task.initialize_arm):
                    step()
                    self.assertIs(task.live_preview, valid)
                self.assertFalse(task.ready)
                ft.KunweiForceSensor.return_value.read.return_value = np.full(6, np.nan)
                with self.assertRaisesRegex(RuntimeError, "传感器"):
                    task.execute()
                self.assertFalse(task.ready)
                self.assertEqual(launch.call_count, 2)
                ft.KunweiForceSensor.return_value.read.return_value = np.zeros(6)
                task.execute()
            self.assertTrue(task.ready)
            self.assertIs(task.live_preview, valid)
            self.assertEqual(task.run, root / "log")
            self.assertEqual(launch.call_count, 3)
            for invocation in launch.call_args_list:
                self.assertEqual(invocation.args[0], plan)
                self.assertEqual(invocation.kwargs["digests"], valid[1])
            task.preview.assert_not_called()
            localize.save_cycle.assert_not_called()
            plan.write_bytes(b"replaced")
            with self.assertRaisesRegex(RuntimeError, "文件"):
                task.execute()
            self.assertEqual(launch.call_count, 3)

            # Never grant a start if the plan changes while the viewer is open.
            plan.write_bytes(valid[1][plan])
            task.show_sim.side_effect = lambda _: plan.write_bytes(b"changed while viewing")
            with self.assertRaisesRegex(RuntimeError, "回放期间"):
                task.review_live_plan()
            self.assertIsNone(task.live_preview)
            self.assertEqual(launch.call_count, 3)

    def test_section_seven_refreshes_old_kernel_before_capture(self):
        import inspect
        from modules.massage import localize
        root = Path(localize.__file__).resolve().parents[2]
        def old_estimator(source, *, radius_m=.05, max_tilt_deg=45.):
            raise AssertionError("cached estimator should never run")
        def stop_at_capture(*args, **kwargs):
            inspect.signature(task.localize.estimate_surface_frame).bind(
                "located.npz", max_tilt_deg=None, finger_weights=np.ones(5))
            raise RuntimeError("capture intercepted")

        task = self.session()
        task.root = root
        task.arm_state, task.home_state, task.hand_state = {"arm_enabled":True}, {}, {}
        ft = Mock()
        ft.KunweiForceSensor.return_value.read.return_value = np.zeros(6)
        with patch.object(localize, "estimate_surface_frame", old_estimator), patch("modules.forcesensor.KunweiForceSensor", ft.KunweiForceSensor), patch.object(workflow.subprocess, "run", stop_at_capture):
            with self.assertRaisesRegex(RuntimeError, "capture intercepted"):
                task.prepare()

    def test_preview_uses_current_capture_and_never_falls_back_on_failure(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            sensor = Mock()
            loc = Mock()
            from modules.massage.weighted_normal import demo_weights
            loader = patch("modules.massage.notebook_setup.refresh_surface_modules",
                           return_value=(loc, demo_weights))
            loader.start()
            self.addCleanup(loader.stop)
            loc.estimate_surface_frame.return_value = dict(used_cloud=True, reason="ok", shoulders_base_m=np.zeros((2, 3)))

            task = self.session(root)
            self.enterContext(patch.object(workflow, "subprocess", sensor))
            display = self.enterContext(patch.object(workflow, "display"))
            bench = self.enterContext(patch.object(workflow, "bench", SimpleNamespace(
                digest=workflow.bench.digest, check_photo_pose=Mock())))
            self.enterContext(patch.object(workflow, "plt"))
            plan = root / "plan.npz"
            np.savez(plan, repeats=3, period=1., thumb_target_m=np.zeros(3),
                     thumb_lift_deg=9., wrist_yaw_deg=-4., descend_motion_s=13., descend_duration_s=13.8,
                     hover_offset_shoulder_m=[.03,-.03,.12098], hover_offset_base_m=[.03,-.03,.12098], T_base_shoulder=np.eye(4), descend_speed_scale=.5, finger_clearance_mm=10., cloud_inflation_mm=10., precontact_m=.016,
                     thumb_pad_target_m=np.zeros(3), thumb_normal_base=np.array([0., 0., 1.]))
            bench.position_plan = Mock(return_value=plan)
            cm = Mock()
            cm.simulate_compliant_dry_run.return_value = dict(
                descend_fd_shoulder_n=np.array([0., -3.737, 1.318]),
                descend_fd_base_n=np.array([0., -3.737, 1.318]),
                thumb_resample_frames=6, touch_force_n=3.4, thumb_force_n=3.2,
                neck_guard_checked=True, finger_gap_mm=10.1, cloud_inflation_mm=10., precontact_m=.016, touch_triggered=True, back_triggered=True, compliant_peak_force_n=1., other_contact_n=np.zeros(1),
                thumb_passed=True, thumb_closed_passed=True, command_joint=np.zeros((1,6)),
                deviation_m=np.zeros(1), stage=np.array(["Hover above"]))
            cm.simulate_compliant_dry_run.side_effect = lambda *a, **kw: dict(
                cm.simulate_compliant_dry_run.return_value, vision_z_error_mm=kw["vision_z_error_mm"])
            # The notebook reloads the controller before preview. Keep the fake controller here.
            reload_controller = patch("importlib.reload", side_effect=lambda module: module)
            reload_controller.start()
            self.addCleanup(reload_controller.stop)

            self.enterContext(patch.object(workflow.cm, "simulate_compliant_dry_run", cm.simulate_compliant_dry_run))
            self.enterContext(patch.object(workflow.cm, "plot_compliant_run"))
            self.enterContext(patch.object(workflow.cm, "DEFAULT_GRAVITY_CAL", root/"cal.json"))
            task.prepare()
            self.assertEqual(task.controller.stiffness_descend[:3], (20., 20., 20.))
            self.assertEqual(task.controller.desired_descend_force_shoulder_n, (0., -3.737, 1.318))
            with self.assertRaisesRegex(RuntimeError, "肩部系"):
                task.verify_sim({**cm.simulate_compliant_dry_run.return_value,
                                  "descend_fd_shoulder_n": np.array([0.,-4.,0.])})
            self.assertEqual(task.controller.touch_stop_force_n, 3.)
            np.testing.assert_allclose(bench.position_plan.call_args.kwargs["hover_offset_shoulder_m"], [.03,-.03,.12098])
            for key in ("descend_speed_scale", "thumb_lift_range", "wrist_yaw_range", "finger_clearance_mm", "cloud_inflation_mm"):
                self.assertEqual(bench.position_plan.call_args.kwargs[key], task.approach[key])
            def check_dual_preview(offsets, live):
                args = bench.position_plan.call_args.kwargs
                self.assertEqual(args["height_offsets_mm"], offsets)
                self.assertEqual(args["read_live"], live)
                sims = cm.simulate_compliant_dry_run.call_args_list
                self.assertEqual([c.kwargs["vision_z_error_mm"] for c in sims], list(offsets))
                self.assertEqual([c.kwargs["rigid_baseline"] for c in sims], [False, True])
                self.assertTrue(all(c.args[0] == plan and c.kwargs["mujoco_contact"] for c in sims))
                with np.load(plan.with_name("mujoco_contact.npz")) as log:
                    np.testing.assert_equal(log["checked_heights_mm"], offsets)
                    self.assertEqual(float(log["vision_z_error_mm"]), offsets[-1])
                cm.simulate_compliant_dry_run.reset_mock()
            check_dual_preview((0.,12.), False)
            with self.assertRaisesRegex(RuntimeError, "重采"):
                task.verify_sim({**cm.simulate_compliant_dry_run.return_value, "thumb_resample_frames": 0})
            self.assertEqual(task.controller.thumb_tolerance_m, .030)
            self.assertEqual(task.controller.thumb_moment_tolerance_m, .02)
            self.assertIs(bench.position_plan.call_args.kwargs["thumb_frame"], task.surface)
            for key in ("thumb_passed", "thumb_closed_passed"):
                with self.assertRaisesRegex(RuntimeError, "拇指"):
                    task.verify_sim({**cm.simulate_compliant_dry_run.return_value, key:False})
            self.assertGreater(task.controller.back_soften_s, 0)
            self.assertGreater(task.controller.back_target_speed_m_s, 0)
            self.assertEqual(task.controller.back_search_range_m, .20)
            self.assertLess(task.controller.back_min_stiffness_n_m, task.controller.stiffness_close[0])
            with self.assertRaisesRegex(RuntimeError, "贴背"):
                task.verify_sim(dict(touch_triggered=True, back_triggered=False))
            sensor.run.assert_not_called()
            loc.save_cycle_from_json.assert_called_once_with(
                task.motion_path, task.saved_target, task.out / "localization")
            ft = Mock()
            self.enterContext(patch("modules.forcesensor.KunweiForceSensor", ft.KunweiForceSensor))

            task.arm_state, task.home_state, task.hand_state, task.live_preview = {"arm_enabled": True}, {}, {}, object()
            ft.KunweiForceSensor.return_value.read.return_value = np.full(6, np.nan)
            with self.assertRaisesRegex(RuntimeError, "传感器"):
                task.prepare()
            sensor.run.assert_not_called()
            self.assertFalse(task.ready)
            self.assertIsNone(task.live_preview)
            ft.KunweiForceSensor.return_value.read.return_value = np.zeros(6)
            def capture_or_view(cmd, **kw):
                if str(cmd[1]).endswith("massage_shoulder_capture.py"):
                    ft.KunweiForceSensor.return_value.disconnect.assert_called()
                    np.savez(cmd[2], joint=np.zeros(6))
                else:
                    self.assertTrue(str(cmd[1]).endswith("view_compliant_contact.py"))
            sensor.run.side_effect = capture_or_view

            workflow.cm.DEFAULT_GRAVITY_CAL.touch()
            loc.save_cycle.return_value = root / "located.npz"
            loc.save_cycle.return_value.touch()
            def save_cycle(motion, snapshot, eye, folder, *, on_located, refine_geometry):
                self.assertTrue(refine_geometry)
                on_located({"count":20})
                return loc.save_cycle.return_value
            loc.save_cycle.side_effect = save_cycle
            loc.draw_shoulder_image.return_value = root / "overlay.png"
            with np.load(plan) as old:
                attrs = dict(old)
            np.savez(plan, **attrs, start=np.zeros(22), live_start=True, source_sha="source")
            workflow_digest = bench.digest
            bench.digest = lambda p: "source" if p == loc.save_cycle.return_value else workflow_digest(p)
            bench.position_plan.reset_mock()
            with patch("IPython.display.Image"):
                task.prepare()
            self.assertEqual(sensor.run.call_count, 2)  # one capture and one viewer
            self.assertIsNotNone(task.live_preview)
            snapshot = Path(sensor.run.call_args_list[0].args[0][2])
            self.assertEqual(task.snapshot, snapshot)
            bench.check_photo_pose.assert_called_once()
            np.testing.assert_array_equal(bench.check_photo_pose.call_args.args, np.zeros((2,6)))
            loc.draw_shoulder_image.assert_called_once_with(snapshot, {"count":20})
            loc.save_cycle.assert_called_once()
            self.assertEqual(loc.save_cycle.call_args.args, (task.motion_path, snapshot, task.hand_eye, task.out/"localization"))
            self.assertIs(task.located, loc.save_cycle.return_value)
            bench.position_plan.assert_called_once()
            check_dual_preview((12.,0.), True)
            display.side_effect = lambda _: task.hand_eye.write_bytes(b"changed")
            with patch("IPython.display.Image"), self.assertRaisesRegex(RuntimeError, "标定"):
                task.prepare()
            self.assertIsNone(task.live_preview)
            loc.save_cycle.reset_mock()
            sensor.run.side_effect = RuntimeError("相机不可用")
            with self.assertRaisesRegex(RuntimeError, "相机不可用"):
                task.prepare()
            self.assertIsNone(task.located)
            self.assertIsNone(task.surface)
            loc.save_cycle_from_json.assert_called_once()
            loc.save_cycle.assert_not_called()

    def test_photo_pose_move_precedes_single_capture(self):
        import massage_bench as bench
        target = (-84.575, 73.917, -100.86, 168.631, 91.556, -345.544)
        with (
            TemporaryDirectory() as tmp,
            patch("modules.massage.notebook_setup.refresh_surface_modules", return_value=(Mock(), Mock())),
            patch("importlib.reload", side_effect=lambda m: m),
            patch.object(bench, "move_to_photo_pose") as move,
        ):
            capture = Mock()

            task = self.session(Path(tmp), pose=target)
            task.arm_state = dict(arm_enabled=True, arm_joint=np.zeros(6))
            self.enterContext(patch.object(workflow, "subprocess", capture))
            ft = Mock()
            ft.KunweiForceSensor.return_value.read.return_value = np.zeros(6)
            self.enterContext(patch("modules.forcesensor.KunweiForceSensor", ft.KunweiForceSensor))

            task.home_state, task.hand_state = {}, {}
            move.side_effect = TimeoutError("未到位")
            with self.assertRaisesRegex(TimeoutError, "未到位"):
                task.prepare()
            capture.run.assert_not_called()
            move.side_effect = None
            move.return_value = np.radians(target)
            def take_picture(cmd, **kw):
                self.assertEqual(move.call_count, 2)
                np.savez(cmd[2], joint=np.zeros(6))
            capture.run.side_effect = take_picture
            with self.assertRaisesRegex(ValueError, "拍照"):
                task.prepare()
            self.assertEqual(capture.run.call_count, 1)
            self.assertEqual(move.call_count, 2)
            self.assertIsNone(task.live_preview)
            task.localize.save_cycle.assert_not_called()

    def test_mujoco_window_replays_current_simulation_without_video(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "mujoco_contact.npz"
            runner = Mock()

            task = self.session(root)
            self.enterContext(patch.object(workflow, "subprocess", runner))
            with self.assertRaises(RuntimeError):
                task.replay()
            runner.run.assert_not_called()
            archive.touch()
            task.offline_sim = archive
            for speed in (3.0, 6.0):
                runner.run.reset_mock()
                task.replay(speed)
                runner.run.assert_called_once_with(
                    [sys.executable, str(root / "scripts/view_compliant_contact.py"), str(archive),
                     "--speed", str(speed)], cwd=root, check=True,
                )

    def test_contact_viewer_uses_task_frame_when_finger_forces_are_absent(self):
        import os
        with patch.dict(os.environ):
            from scripts.view_compliant_contact import replay_metrics
        log = dict(R_base_task=np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]),
                   command_pos_m=np.array([[.001, .002, .003]]),
                   target_pos_m=np.array([[0., .001, .005]]))
        labels, values, unit = replay_metrics(log)
        self.assertEqual(unit, "mm")
        np.testing.assert_allclose(values, [[1., -1., -2.]])
        log["finger_load_n"] = np.array([[3., 2., 1., 0., 0.]])
        labels, values, unit = replay_metrics(log)
        self.assertEqual(unit, "N")
        np.testing.assert_array_equal(values, log["finger_load_n"])

    def test_arm_and_hand_are_separate_before_localization(self):

        task = self.session(pose=(0.,)*6)
        bench = self.devices(task)
        bench.initialize_arm.return_value = dict(arm_enabled=True, arm_joint=np.zeros(6))
        task.initialize_arm()
        self.assertFalse(task.ready)
        bench.initialize_arm.assert_called_once_with(task.robot, move_arm_to_pose=True,
                                                  arm_joint_deg=(0.,)*6, confirm=None)
        bench.initialize_hand.assert_not_called()
        task.home_hand("机械回零")
        sensor = Mock()
        sensor.KunweiForceSensor.return_value.read.return_value = np.zeros(6)
        devices = patch("modules.forcesensor.KunweiForceSensor", sensor.KunweiForceSensor)
        devices.start()
        self.addCleanup(devices.stop)
        with self.assertRaises(RuntimeError):
            task.check_wrist_sensor()
        self.assertFalse(task.ready)
        task.enable_hand()
        task.check_wrist_sensor()
        self.assertTrue(task.ready)
        bench.initialize_arm.assert_called_once()
        self.assertEqual(bench.initialize_hand.call_args_list, [
            call(task.robot, hand_home=True, hand_enable=False, hand_zero_open=False, confirm=None),
            call(task.robot, hand_home=False, hand_enable=True, hand_zero_open=False, confirm=None),
        ])
        task.live_preview = valid = object()
        bench.initialize_hand.side_effect = RuntimeError("回零超时")
        with self.assertRaisesRegex(RuntimeError, "回零超时"):
            task.home_hand("机械回零")
        self.assertFalse(task.ready)
        self.assertIs(task.live_preview, valid)
        with self.assertRaises(RuntimeError):
            task.check_wrist_sensor()
        with self.assertRaisesRegex(RuntimeError, "6.2"):
            task.execute()


if __name__ == "__main__":
    unittest.main()
