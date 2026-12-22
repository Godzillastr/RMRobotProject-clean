"""Offline checks for the MediaPipe thumb-first approach."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import massage_bench as bench
import compliant_massage as cm
import massage_thumb as thumb
from test_massage_bench import _make_located_fixture


class ThumbTest(unittest.TestCase):
    def test_inflation_rejects_index_and_limits_thumb_exception(self):
        import mujoco as mj
        model = bench.hw.load_model()
        data = mj.MjData(model)
        mj.mj_fwdPosition(model, data)
        for link in ("right_base_link", "right_index_link_2", "right_thumb_link_4"):
            gid = next(g for g, b in enumerate(model.geom_bodyid)
                       if model.body(b).name == link and model.geom_contype[g])
            mesh = model.mesh(model.geom_dataid[gid])
            v = model.mesh_vert[int(mesh.vertadr[0]):int(mesh.vertadr[0]+mesh.vertnum[0])]
            direction = data.geom_xmat[gid].reshape(3, 3)[:, 2]
            point = data.geom_xpos[gid] + data.geom_xmat[gid].reshape(3, 3) @ v[v[:, 2].argmax()]
            layer = thumb.CloudLayer(model, [point + .009*direction], 10.)
            self.assertTrue(layer.blocked(data, None))
            self.assertEqual(bool(layer.blocked(data, point)), link != "right_thumb_link_4")
            self.assertTrue(layer.blocked(data, point - .05*direction))
        with self.assertRaises(ValueError):
            thumb.CloudLayer(model, [], 10.)

    def test_precontact_retracts_arm_and_preserves_contact_and_hover(self):
        with TemporaryDirectory() as tmp:
            path = _make_located_fixture(Path(tmp))
            model = bench.hw.load_model()
            kin = thumb.kinematics(model)
            q = np.load(path)["q_rad"][0]
            n = np.array([0., 0., 1.])
            _, point = thumb.points(kin, q, n)
            xy = np.mgrid[-.02:.021:.002,-.02:.021:.002].reshape(2,-1).T
            frame = dict(used_cloud=True, cloud_base=point + np.c_[xy,np.zeros(len(xy))],
                         finger_normals_base=np.tile(n,(5,1)), R_base_surface=np.eye(3))
            opts = dict(thumb_frame=frame, height_offsets_mm=(0.,), hover_height_m=.05)
            with np.load(bench.position_plan(path, tmp, {}, **opts)) as saved:
                original = dict(saved)
            with np.load(bench.position_plan(path, tmp, {}, cloud_inflation_mm=10., **opts)) as plan:
                self.assertGreaterEqual(float(plan["precontact_m"]), .010)
                np.testing.assert_allclose(plan["thumb_target_m"], original["thumb_target_m"])
                np.testing.assert_allclose(plan["q_hover"], original["q_hover"], atol=1e-5)
                end = plan["qpos"][plan["stage_frames"][2], plan["active_indices"]]
                np.testing.assert_allclose(thumb.points(kin,end,n)[1],
                                           point + n*plan["precontact_m"], atol=1e-5)
                cfg = cm.CompliantConfig(thumb_tolerance_m=.03, back_soften_s=3.,
                    back_stop_force_n=3., desired_descend_force_n=4., touch_stop_force_n=3.)
                thumb.from_plan(dict(plan), frame, cfg, model)
                with self.assertRaises(ValueError):
                    thumb.from_plan(dict(plan, precontact_m=0.), frame, cfg, model)

    def test_position_and_wrench_are_independent(self):
        p = np.array([.08, .12, .10])
        n = np.array([0., 0., 1.])
        f = 3.5*n
        w = np.r_[f, np.cross(p, f)]
        def check(point, wrench):
            return thumb.measure(point, p, n, np.zeros(3), wrench,
                                 tolerance=.01, moment_tolerance=.02, threshold=3.)
        ok = check(p, w)
        self.assertTrue(ok['passed'])
        self.assertFalse(check(p, np.zeros(6))['passed'])
        self.assertFalse(check(p, -w)['passed'])
        self.assertFalse(check(p + n*.012, w)['passed'])
        self.assertFalse(check(p + [.012,0,0], w)['passed'])
        self.assertFalse(check(p, np.r_[f, np.zeros(3)])['passed'])
        with self.assertRaises(ValueError):
            check(p*np.nan, w)

    def test_plan_preshapes_only_thumb_and_aligns_contact(self):
        with TemporaryDirectory() as tmp:
            path = _make_located_fixture(Path(tmp))
            model = bench.hw.load_model()
            kin = thumb.kinematics(model)
            q = np.load(path)['q_rad'][0]
            n = np.array([0., 0., 1.])
            _, point = thumb.points(kin, q, n)
            target = point - .004*n
            frame = dict(used_cloud=True, cloud_base=target[None],
                         finger_normals_base=np.array([n]*5))
            with self.assertRaisesRegex(ValueError, '点云'):
                bench.position_plan(path, Path(tmp), {}, thumb_frame=frame)
            xy = np.mgrid[-.04:.041:.004,-.04:.041:.004].reshape(2,-1).T
            frame['cloud_base'] = target + np.c_[xy, np.zeros(len(xy))]
            base = thumb.target(frame, kin, q, np.zeros(16), 5.)
            turn = thumb.target(frame, kin, q, np.zeros(16), 5., -5.)
            np.testing.assert_allclose(turn["thumb_target_m"], base["thumb_target_m"])
            rot = turn["thumb_rotation_base"]
            _, support = thumb.points(kin, q, rot.T @ n)
            np.testing.assert_allclose(rot @ support + turn["thumb_shift_m"], target, atol=1e-7)
            self.assertFalse(np.allclose(rot, base["thumb_rotation_base"]))
            archive = bench.position_plan(path, Path(tmp), {}, thumb_frame=frame)
            with np.load(archive) as a:
                _, i, j, k, _ = a['stage_frames']
                traj = a['qpos'][:, a['active_indices']]
                np.testing.assert_allclose(traj[:j+1,10:]-traj[0,10:], 0., atol=1e-9)
                np.testing.assert_allclose(traj[i:k+1,6:10]-q[6:10],0.,atol=1e-9)
                np.testing.assert_allclose(traj[int(a['thumb_preshape_start']):i,:6]-traj[i,:6],0.,atol=1e-7)
                np.testing.assert_allclose(thumb.points(kin,traj[j],n)[1],target,atol=1e-5)
                self.assertGreater(i-int(a['thumb_preshape_start']),0)
                self.assertEqual(a["thumb_lift_deg"], 5.)
                cfg = cm.CompliantConfig(thumb_tolerance_m=.010, back_soften_s=3.,
                                         back_stop_force_n=3., desired_descend_force_n=4.,
                                         touch_stop_force_n=3.)
                guard = thumb.from_plan(dict(a), frame, cfg, model)
                tcp = cm.RM65Kinematics("RM65-B").forward(traj[j,:6])
                force = 3.5*n
                guard.verify(traj[j], tcp, np.r_[force, np.cross(target-tcp[:3,3], force)])
                guard.guard(tcp)
                tcp[:3,3] += .012*n
                with self.assertRaisesRegex(RuntimeError, "偏离目标"):
                    guard.guard(tcp)
                changed = dict(a, thumb_target_m=target+.02*n)
                with self.assertRaisesRegex(ValueError, "落点"):
                    thumb.from_plan(changed, frame, cfg, model)
                with self.assertRaisesRegex(ValueError, "重新生成"):
                    thumb.from_plan({}, frame, cfg, model)
                np.testing.assert_allclose(a['thumb_target_m'], target, atol=1e-5)

    def test_feedback_gates_four_finger_closure(self):
        from test_compliant_massage import CompliantMassageTests, _FakeSensor
        for case in ("ok", "wrong_moment", "hand_lag", "lost_after_close", "early"):
            with self.subTest(case=case), TemporaryDirectory() as tmp:
                args, options, arm, stages = CompliantMassageTests()._mock_run(tmp)
                path, _, frame, _ = args
                hand = options["devices_fn"]()[1]
                model = cm.hw.load_model()
                kin = thumb.kinematics(model)
                q = np.tile(model.qpos0, (181, 1))
                q[:, kin.addresses[:6]] = arm.q
                q[20:, kin.addresses[6]] = .01
                q[100:, kin.addresses[10]] = .01
                q[:, kin.followers] = q[:, kin.drivers]
                n = np.array([0., -1., 0.])
                pad, point = thumb.points(kin, q[80, kin.addresses], n)
                frame.update(used_cloud=True, finger_normals_base=np.tile(n, (5, 1)))
                extra = {}
                if case == "early":
                    pad, point = pad - .012*n, point - .012*n
                    extra = dict(cloud_inflation_mm=10., precontact_m=.012)
                np.savez(path, time_s=np.arange(len(q))*.005, qpos=q, live_start=True, **extra,
                         stage=np.repeat(stages, [40,40,60,41]), stage_frames=[0,40,80,140,180],
                         thumb_target_m=point, thumb_pad_target_m=pad, thumb_normal_base=n,
                         thumb_preshape_start=0, model_sha=bench.digest(cm.hw.replay.MODEL))
                cfg = cm.CompliantConfig(
                    zero_samples=1, deadband=(0.,)*6, lpf_alpha=1., touch_stop_force_n=3.,
                    desired_descend_force_n=4., stiffness_close=(100.,)*3+(40.,)*3, back_stop_force_n=3., back_soften_s=.1,
                    desired_back_force_n=3.5, force_ramp_s=.01, thumb_tolerance_m=.010)
                robot = cm.RM65Kinematics("RM65-B")
                def read():
                    if len(arm.sent) < 42 or (case == "lost_after_close" and hand.q[4] and not arm.servo_active):
                        return np.zeros(6)
                    pose = robot.forward(arm.q)
                    f = n * (1.2 if case == "early" else 3.5)
                    tau = np.cross(point - pose[:3, 3], f)
                    if case == "wrong_moment":
                        tau[0] += .15
                    return (np.stack([f, tau]) @ pose[:3, :3]).ravel()
                options["sensor_factory"] = lambda _: _FakeSensor(read)
                def actual_hand():
                    self.assertFalse(arm.servo_active)
                    pos = hand.q.copy()
                    if case == "hand_lag" and len(arm.sent) > 41:
                        pos[0] += .3
                    return pos
                hand.get_joint_positions = actual_hand
                if case == "ok":
                    cm.execute_compliant(*args, cfg, **options)
                else:
                    with self.assertRaisesRegex((ValueError, RuntimeError), "预接触" if case == "early" else "拇指|贴背"):
                        cm.execute_compliant(*args, cfg, **options)
                self.assertFalse(arm.servo_active)
                with np.load(next(Path(tmp).glob("compliant_run_*/compliant_run.npz"))) as log:
                    self.assertEqual(bench.STAGE_MASSAGE in log['stage'], case == "ok")
                    self.assertEqual(bench.STAGE_CLOSE in log['stage'], case in ("ok", "lost_after_close"))
                    self.assertAlmostEqual(hand.q[0], .01)
                    self.assertAlmostEqual(hand.q[4], .01 if case in ("ok","lost_after_close") else 0.)
                    if case == "ok":
                        self.assertTrue(log['thumb_passed'] and log['thumb_closed_passed'])

    def test_grid_prefers_small_yaw_and_rejects_invalid_limits(self):
        pairs = list(thumb.pose_grid((5,10), (-10,10)))
        self.assertEqual(len(set(pairs)), 126)
        self.assertEqual(pairs[:6], [(lift, 0) for lift in range(5, 11)])
        self.assertIn((10, -5), pairs)
        for lift, yaw in (((10, 5), (0, 0)), ((5, 11), (-5, 5)), ((5, 6), (-11, 0)),
                          ((4, np.nan), (0, 1)), ((5, 8), (1, -1))):
            with self.assertRaises(ValueError):
                list(thumb.pose_grid(lift, yaw))

    def test_gap_includes_inner_links_and_final_hold_but_ignores_visuals(self):
        import mujoco as mj
        from types import SimpleNamespace
        links = "".join(
            f'<body name="right_{name}_link_{i}" pos="0 0 {0 if (name, i) == ("index", 3) else .03}">'
            '<geom type="sphere" size=".005"/><geom type="sphere" size=".04" '
            'contype="0" conaffinity="0"/></body>'
            for name in thumb.FINGERS for i in range(1, 5))
        model = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><geom name="shoulder" type="box" size=".2 .2 .01" pos="0 0 -.01"/>'
            '<body><joint type="slide" axis="0 0 1"/><inertial pos="0 0 0" mass="1" '
            f'diaginertia=".1 .1 .1"/>{links}</body></worldbody></mujoco>')
        plant = SimpleNamespace(model=model, data=mj.MjData(model), history=[(np.array([.009]),)])
        plant.data.qpos[:] = .010
        self.assertAlmostEqual(thumb.check_simulated_clearance(plant, 3.), 4.)
        plant.data.qpos[:] = .007
        with self.assertRaisesRegex(thumb.EarlyFingerContact, "2.00 mm"):
            thumb.check_simulated_clearance(plant, 3.)

    def test_live_search_requires_same_pose_and_two_clear_heights(self):
        options = dict(thumb_lift_range=(5, 10), wrist_yaw_range=(-10, 10),
                       descend_speed_scale=.5, finger_clearance_mm=3.)
        plan = dict(thumb_lift_deg=10., wrist_yaw_deg=-5., descend_speed_scale=.5, finger_clearance_mm=3.)
        log = dict(thumb_lift_deg=10., wrist_yaw_deg=-5., checked_heights_mm=[12.,0.], checked_gaps_mm=[3.,6.])
        thumb.verify_live_search(plan, log, options)
        for changes in (dict(checked_heights_mm=[0.,0.]), dict(checked_gaps_mm=[2.9, 6.]),
                        dict(checked_gaps_mm=[np.nan, 6.]), dict(wrist_yaw_deg=5.)):
            with self.assertRaises(RuntimeError):
                thumb.verify_live_search(plan, {**log, **changes}, options)

    def test_reject_stale_or_incomplete_inflation_review(self):
        opts = dict(thumb_lift_range=(5,10), wrist_yaw_range=(-10,10),
                    descend_speed_scale=.5, finger_clearance_mm=10., cloud_inflation_mm=10.)
        plan = dict(opts, thumb_lift_deg=8., wrist_yaw_deg=0., precontact_m=.019)
        log = dict(thumb_lift_deg=8., wrist_yaw_deg=0., precontact_m=.019,
                   checked_heights_mm=[12.,0.], checked_gaps_mm=[10.5,17.], checked_cloud_mm=[10.,10.])
        thumb.verify_live_search(plan, log, opts)
        for change in (dict(checked_cloud_mm=[]), dict(checked_cloud_mm=[10.,3.]),
                       dict(precontact_m=.010), dict(checked_cloud_mm=[10.])):
            with self.assertRaisesRegex(RuntimeError, "膨胀"):
                thumb.verify_live_search(plan, dict(log, **change), opts)

    def test_offline_and_live_use_the_same_checks_and_keep_the_selected_replay(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.npz"
            np.savez(path, thumb_lift_deg=8., wrist_yaw_deg=-1.)
            for live in (False, True):
                for replay, expected in ((0., (12., 0.)), (12., (0., 12.))):
                    with self.subTest(live=live, replay=replay):
                        calls, checked = [], []
                        def build(offsets, rejected):
                            self.assertEqual(offsets, expected)
                            self.assertFalse(rejected)
                            return path
                        def simulate(plan, offset):
                            self.assertEqual(plan, path)
                            calls.append(offset)
                            return dict(finger_gap_mm=4. + offset, vision_z_error_mm=offset)
                        selected, log = thumb.preview_with_clearance(
                            build, simulate, lambda x: checked.append(x["vision_z_error_mm"]),
                            height_mm=replay, live=live)
                        self.assertEqual(path, selected)
                        self.assertEqual(calls, list(expected))
                        self.assertEqual(checked, calls)
                        np.testing.assert_array_equal(log["checked_heights_mm"], expected)
                        np.testing.assert_array_equal(log["checked_gaps_mm"], np.array(expected)+4.)
                        self.assertEqual(log["vision_z_error_mm"], replay)

    def test_offline_preview_rejects_a_failed_or_mislabeled_height(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.npz"
            np.savez(path, thumb_lift_deg=8., wrist_yaw_deg=-1.)
            def simulate(_, height):
                if height == 12.:
                    raise RuntimeError("复核力不足")
                return dict(finger_gap_mm=4., vision_z_error_mm=height)
            with self.assertRaisesRegex(RuntimeError, "12 mm.*复核力不足"):
                thumb.preview_with_clearance(lambda *_: path, simulate, lambda _: None,
                                             height_mm=0., live=False)
            with self.assertRaisesRegex(RuntimeError, "偏差"):
                thumb.preview_with_clearance(
                    lambda *_: path, lambda *_: simulate(path, 0.), lambda _: None,
                    height_mm=0., live=False)

    def test_retry_rechecks_both_heights_on_one_candidate(self):
        trials, verified = [], []
        with TemporaryDirectory() as tmp:
            def build(offsets, rejected):
                yaw = 0 if not rejected else -5
                path = Path(tmp) / f"{yaw}.npz"
                np.savez(path, thumb_lift_deg=10, wrist_yaw_deg=yaw)
                return path
            def simulate(plan, offset):
                yaw = int(plan.stem)
                trials.append((yaw, offset))
                if yaw == 0 and offset == 0.:
                    raise thumb.EarlyFingerContact("食指第 3 节")
                return dict(finger_gap_mm=4., trial=(yaw, offset), vision_z_error_mm=offset)
            plan, log = thumb.preview_with_clearance(
                build, simulate, lambda log: verified.append(log["trial"]), height_mm=0., live=True)
            self.assertEqual(trials, [(0,12.), (0,0.), (-5,12.), (-5,0.)])
            self.assertEqual(verified, [(0,12.), (-5,12.), (-5,0.)])
            self.assertEqual((plan.stem, log["trial"]), ("-5", (-5, 0.)))
            np.testing.assert_array_equal(log["checked_heights_mm"], [12., 0.])

    def test_no_retry_on_other_failures_or_repeated_pose(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.npz"
            np.savez(path, thumb_lift_deg=10., wrist_yaw_deg=0.)
            attempts = []
            def build(offsets, rejected):
                attempts.append(path)
                return path
            def validate(_):
                raise RuntimeError("轨迹不合格")
            with self.assertRaisesRegex(RuntimeError, "轨迹不合格"):
                thumb.preview_with_clearance(build, lambda _, h: {"vision_z_error_mm": h}, validate, height_mm=0., live=True)
            self.assertEqual(attempts, [path])
            attempts.clear()
            def blocked(*_):
                raise thumb.EarlyFingerContact("中指")
            with self.assertRaisesRegex(RuntimeError, "重复"):
                thumb.preview_with_clearance(build, blocked, validate, height_mm=12., live=False)
            self.assertEqual(attempts, [path, path])

    def test_hover_moves_away_from_neck_then_returns_without_side_force(self):
        with TemporaryDirectory() as tmp:
            path = _make_located_fixture(Path(tmp))
            with np.load(path) as saved:
                data = dict(saved)
            axis = np.array([-.8, .6, 0.])
            back = np.array([.6, .8, 0.])
            data["shoulders_base_m"] = np.array([[.24,-.18,.03], [0.,0.,0.]])
            np.savez(path, **data)
            kin = thumb.kinematics(bench.hw.load_model())
            n = np.array([0., 0., 1.])
            _, contact = thumb.points(kin, data["q_rad"][0], n)
            xy = np.mgrid[-.04:.041:.004,-.04:.041:.004].reshape(2,-1).T
            frame = dict(used_cloud=True, cloud_base=contact + np.c_[xy, np.zeros(len(xy))],
                         finger_normals_base=np.tile(n,(5,1)))
            def plan(outward, height=.05, **options):
                archive = bench.position_plan(path, Path(tmp), {}, thumb_frame=frame,
                    hover_height_m=height, hover_back_m=.025, hover_outward_m=outward, **options)
                with np.load(archive) as saved:
                    return dict(saved)
            base, moved = plan(0.), plan(.025)
            robot = cm.RM65Kinematics("RM65-B")
            def xyz(q):
                return robot.forward(q[:6])[:3, 3]
            np.testing.assert_allclose(xyz(moved["q_hover"]) - xyz(base["q_hover"]), .025*axis, atol=1e-6)
            np.testing.assert_allclose(moved["hover_offset_base_m"], .05*n+.025*(axis+back), atol=1e-9)
            _, i, j, _, _ = moved["stage_frames"]
            traj = moved["qpos"][:, moved["active_indices"]]
            delta = np.stack([xyz(q) for q in traj[i:j+1:5]]) - xyz(moved["primitive_start"])
            self.assertLessEqual(np.diff(delta @ axis).max(), .00005)
            last = delta[delta[:,2] < .023]
            self.assertGreater(len(last), 10)
            np.testing.assert_allclose(last[:,:2], 0., atol=.0001)
            np.testing.assert_allclose(moved["qpos"][j:], base["qpos"][base["stage_frames"][2]:], atol=1e-7)
            raised = plan(.025, height=.08, hover_force_height_m=.05)
            np.testing.assert_allclose(xyz(raised["q_hover"]) - xyz(moved["q_hover"]), .03*n, atol=1e-6)
            np.testing.assert_allclose(raised["hover_offset_base_m"], .08*n+.025*(axis+back), atol=1e-9)
            np.testing.assert_allclose(raised["hover_force_offset_base_m"], moved["hover_force_offset_base_m"])
            np.testing.assert_allclose(raised["thumb_target_m"], moved["thumb_target_m"])
            _, force_dir = cm._resolve_back_and_hover_dirs(moved, frame, np.eye(3), n)
            np.testing.assert_allclose(force_dir, (.05*n+.025*back)/np.hypot(.05,.025), atol=1e-9)
            with self.assertRaises(ValueError):
                plan(-.025)
            data["shoulders_base_m"] = np.zeros((2,3))
            np.savez(path, **data)
            with self.assertRaises(ValueError):
                plan(.025)

    def test_hover_xyz_follows_tilted_shoulder_frame(self):
        from scipy.spatial.transform import Rotation
        with TemporaryDirectory() as tmp:
            path = _make_located_fixture(Path(tmp))
            offset = np.array([.030, -.030, .12098])
            opts = dict(hover_offset_shoulder_m=offset, hover_force_back_m=.05,
                        hover_force_height_m=.05)
            with self.assertRaisesRegex(ValueError, "肩部坐标系"):
                bench.position_plan(path, Path(tmp), {}, **opts)
            with np.load(path) as archive:
                data = dict(archive)
            T = np.eye(4)
            R = Rotation.from_euler("xyz", [3., 5., 175.], degrees=True).as_matrix()
            T[:3, :3], T[:3, 3] = R, [.3, -.4, .15]
            shoulders = np.stack([T[:3, 3] - .3*R[:, 0], T[:3, 3]])
            np.savez(path, **data, T_base_shoulder=T, shoulders_base_m=shoulders)
            robot = cm.RM65Kinematics("RM65-B")
            old = bench.position_plan(path, Path(tmp), {}, hover_height_m=.08,
                                      hover_back_m=.05, hover_force_height_m=.05, hover_outward_m=.025)
            with np.load(bench.position_plan(path, Path(tmp), {}, **opts)) as plan, np.load(old) as prev:
                delta = robot.forward(plan["q_hover"])[:3, 3] - robot.forward(plan["primitive_start"][:6])[:3, 3]
                np.testing.assert_allclose(R.T @ delta, offset, atol=1e-6)
                np.testing.assert_allclose(plan["hover_offset_shoulder_m"], offset)
                np.testing.assert_allclose(plan["hover_offset_base_m"], R @ offset)
                np.testing.assert_allclose(plan["hover_outward_base_m"], R[:, 0] * offset[0])
                np.testing.assert_allclose(plan["hover_force_offset_base_m"], prev["hover_force_offset_base_m"])
            for bad in ([.03, -.03], [.03, np.nan, .12], [.03, .03, .12], [.03, -.03, .5]):
                with self.assertRaises(ValueError):
                    bench.position_plan(path, Path(tmp), {}, hover_offset_shoulder_m=bad)

    def test_descent_speed_changes_only_approach_motion(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = _make_located_fixture(directory)

            def plan(**options):
                archive = bench.position_plan(source, directory, {}, hover_height_m=.05, **options)
                with np.load(archive) as saved:
                    return dict(saved)

            original = plan()
            slow = plan(descend_speed_scale=.5)
            self.assertEqual(float(original["descend_speed_scale"]), 1.)
            self.assertEqual(float(slow["descend_speed_scale"]), .5)
            for stage in (bench.STAGE_HOVER, bench.STAGE_CLOSE, bench.STAGE_MASSAGE):
                np.testing.assert_array_equal(original["qpos"][original["stage"] == stage],
                                              slow["qpos"][slow["stage"] == stage])

            def measure(data):
                a, b = data["stage_frames"][1:3]
                q = data["qpos"][a:b+1, data["active_indices"][:6]]
                end = np.flatnonzero(np.max(np.abs(q - q[-1]), axis=1) > 1e-9)[-1] + 1
                self.assertAlmostEqual(data["descend_motion_s"], end * bench.hw.ARM_PERIOD,
                                       delta=bench.hw.ARM_PERIOD)
                self.assertAlmostEqual(data["descend_duration_s"], (b-a) * bench.hw.ARM_PERIOD)
                return end, len(q)-1-end, np.max(np.abs(np.diff(q, axis=0)))

            t, hold, peak = measure(original)
            t2, hold2, peak2 = measure(slow)
            self.assertAlmostEqual(t2, 2*t, delta=bench.hw.HAND_STRIDE + 2)
            self.assertAlmostEqual(hold2, hold, delta=2)
            self.assertAlmostEqual(peak2 / peak, .5, delta=.02)
            np.testing.assert_allclose(np.diff(slow["time_s"]), bench.hw.ARM_PERIOD)
            for invalid in (0., -.1, .09, 1.1, np.nan, np.inf):
                with self.assertRaisesRegex(ValueError, "下降"):
                    plan(descend_speed_scale=invalid)

    def test_ik_tracks_transformed_cycle_instead_of_limiting_pose_correction(self):
        from scipy.spatial.transform import Rotation
        robot = cm.RM65Kinematics("RM65-B")
        # Two poses and the rigid transform from the 7 degree thumb approach.
        start = np.array([-2.845411, -.74853, -2.141708, 2.261251, -1.350578, -5.683583])
        peak = np.array([-2.797418, -.672110, -2.181167, 2.326834, -1.284301, -5.668255])
        u = (1. - np.cos(2*np.pi*np.arange(48)/48)) / 2
        nominal = start + u[:,None] * (peak - start)
        rotation = Rotation.from_rotvec([-.058749, .107120, 0.]).as_matrix()
        shift = np.array([-.020788, -.021027, -.056664])
        actual = bench._solve_thumb_cycle(robot, nominal, rotation, shift)
        self.assertGreater(np.max(abs(actual[:,4]-nominal[:,4])), .2)
        self.assertLess(np.max(abs(np.roll(actual, 1, axis=0)-actual)), .01)
        for before, after in zip(nominal, actual):
            goal = robot.forward(before)
            pose = robot.forward(after)
            np.testing.assert_allclose(pose[:3,3], rotation @ goal[:3,3]+shift, atol=1e-6)
            np.testing.assert_allclose(pose[:3,:3], rotation @ goal[:3,:3], atol=1e-6)

    def test_ik_rejects_joint_jumps_seam_and_unreachable_target(self):
        robot = cm.RM65Kinematics("RM65-B")
        q = np.tile([-2.8, -.7, -2.1, 2.3, -1.3, -5.7], (8, 1))
        q[3:, 0] += .24
        with self.assertRaisesRegex(ValueError, "2.*3.*J1"):
            bench._solve_thumb_cycle(robot, q, np.eye(3), np.zeros(3))
        q[:, 0] = np.linspace(-2.8, -2.56, len(q))
        with self.assertRaisesRegex(ValueError, "7.*0.*J1"):
            bench._solve_thumb_cycle(robot, q, np.eye(3), np.zeros(3))
        with self.assertRaisesRegex(ValueError, "逆解"):
            bench._solve_thumb_cycle(robot, q, np.eye(3), np.array([4.,0.,0.]))
