"""State and explicit hardware boundaries for the MediaPipe mannequin notebook."""

from contextlib import ExitStack
from datetime import datetime
import importlib
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from IPython.display import display
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from scripts import compliant_massage as cm
from modules.algorithm.kinematics import RM65Kinematics
from . import notebook_setup, motion, mediapipe_demo as demo
from .mediapipe_config import MassageConfig

# Use the same modules as the controller, including after a notebook refresh.
bench = cm.bench
massage_thumb = cm.massage_thumb


class MassageSession:
    """One experiment. Construction and demonstration processing never open devices."""

    def __init__(self, root, config: MassageConfig):
        self.root = Path(root)
        self.config = config
        base = self.root / "workflow/output"
        self.video = base / "capture/dual_dabai" / config.session
        reference = base / "rm65_gaia/massage" / config.reference
        self.static_pose = reference / "motion/motion_primitive.npz"
        self.saved_target = reference / "localization/saved_target_pose.json"
        self.hand_eye = reference / "extrinsics.json"
        self.out = base / "rm65_gaia/massage_mediapipe" / config.session
        for sub in ("localization", "simulation", "runs"):
            (self.out / sub).mkdir(exist_ok=True, parents=True)
        self.robot = dict(robot_host=config.robot_host, robot_port=config.robot_port,
                         tool=config.tool, hand_port=config.hand_port or bench.hw.DEFAULT_HAND_PORT)
        self.motion_path = self.out / "gaia_motion.npz"
        self.task = dict(motion.DEFAULT_TASK, position_weights=[8,4,4,4,6],
                         rotation_weights=[8,1,1,1,1], wrist_delta_sigma_m=.010)
        self.controller = config.controller()
        self.approach = config.approach()
        self.arm_state = self.home_state = self.hand_state = None
        self._photo_pose = config.photo_joint_deg
        self.tracks = self.cycle = self.skill = self.motion_digest = None
        self.vision_error_mm = 0.
        self._clear_preview()

    def _clear_preview(self):
        self.live_preview = self.run = self.located = self.surface = None
        self.live_plan = self.live_sim = self.live_source = self.snapshot = None
        self.offline_plan = self.offline_sim = None
        self.ready = False

    def check_video(self):
        demo.check_video(self.video)

    def track(self, *, retrack=False):
        self._clear_preview()
        self.tracks = self.cycle = self.skill = self.motion_digest = None
        self.tracks = demo.track(self.root, self.video, self.out, self.config, retrack)

    def extract_cycle(self):
        self._clear_preview()
        self.cycle = self.skill = self.motion_digest = None
        if self.tracks is None:
            raise RuntimeError("请先运行第 3 节完成跟踪")
        self.cycle = demo.extract_cycle(self.tracks, self.out)

    def reconstruct(self):
        self._clear_preview()
        self.skill = self.motion_digest = None
        if self.cycle is None:
            raise RuntimeError("请先运行第 4 节提取周期")
        self.skill = demo.reconstruct(self.cycle, self.static_pose, self.out)

    def retarget(self, **weights):
        self._clear_preview()
        self.motion_digest = None
        if self.skill is None:
            raise RuntimeError("请先运行第 5 节估计运动")
        self.task.update(weights)
        demo.retarget(self.skill, self.task, self.motion_path, self.config.session)
        self.motion_digest = bench.digest(self.motion_path)

    def show_motion(self, **options):
        demo.show_motion(self.root, self.out, self.saved_target, self.config, **options)

    def plot_run(self):
        demo.plot_run(self.run, self.out)

    def read_arm(self):
        """Read only. Never enable the arm or change its target."""
        with ExitStack() as stack:
            arm = bench.hw.connect_arm(stack, self.robot, read_only=True)
            q_now = np.asarray(arm.get_joint(), float)

        q_deg = np.degrees(q_now)
        pose = RM65Kinematics("RM65-B").forward(q_now)
        xyz_mm = pose[:3, 3] * 1000.0
        rpy_deg = Rotation.from_matrix(pose[:3, :3]).as_euler("xyz", degrees=True)

        print("当前 J1–J6 (rad):", np.round(q_now, 5).tolist())
        print("当前 J1–J6 (°)  :", np.round(q_deg, 3).tolist())
        print(f"当前 TCP XYZ (mm): {np.round(xyz_mm, 1).tolist()} | RPY (°): {np.round(rpy_deg, 1).tolist()}")
        print("\n可直接复制到 PHOTO_JOINT_DEG：")
        print("PHOTO_JOINT_DEG = (")
        print(f"    {q_deg[0]:.3f}, {q_deg[1]:.3f}, {q_deg[2]:.3f},")
        print(f"    {q_deg[3]:.3f}, {q_deg[4]:.3f}, {q_deg[5]:.3f}")
        print(")")

    def _checked_pose(self):
        if self.config.photo_joint_deg != self._photo_pose:
            raise RuntimeError("拍照位已改变，请从第 1 节新建会话。")
        return self._photo_pose

    def initialize_arm(self):
        self.ready = False
        self.arm_state = {}  # Failed live initialization must never select offline mode.
        pose = self._checked_pose()
        state = bench.initialize_arm(self.robot, move_arm_to_pose=pose is not None,
                                     arm_joint_deg=pose, confirm=None)
        if not state["arm_enabled"]:
            raise RuntimeError("RM65 未使能，请检查机械臂状态。")
        self.arm_state = state

    def _enable_and_check_hand(self, *, software_zero):
        state = bench.initialize_hand(
            self.robot, hand_home=False, hand_enable=True, hand_zero_open=software_zero, confirm=None,
        )
        joints = np.asarray(state["hand_joint"], dtype=float)
        if (state["hand_enabled"] != 16 or joints.shape != (16,) or not np.isfinite(joints).all()
                or np.max(np.abs(joints)) > bench.hw.HAND_ZERO_TOLERANCE):
            raise RuntimeError("GaiaHand 未通过 16 轴使能和零位检查，请检查手指与关节反馈。")
        return state

    def home_hand(self, mode):
        self.ready = False
        self.home_state = self.hand_state = None

        if mode == "软件回零":
            self.home_state = self.hand_state = self._enable_and_check_hand(software_zero=True)
            print("软件回零检查通过，可跳过 6.2.3。")
        elif mode == "机械回零":
            self.home_state = bench.initialize_hand(
                self.robot, hand_home=True, hand_enable=False, hand_zero_open=False, confirm=None,
            )
            print("机械回零已停稳，请运行 6.2.3 使能并检查零位。")
        else:
            raise ValueError('mode 只能选 "软件回零" 或 "机械回零"。')

    def enable_hand(self):
        self.ready = False
        self.hand_state = None
        if self.home_state is None:
            raise RuntimeError("请先运行 6.2.2 完成机械手回零。")
        self.hand_state = self._enable_and_check_hand(software_zero=False)

    def return_to_photo(self):
        """Explicit live action. Never infer a target from a different run."""
        self.ready = False
        pose = self._checked_pose()
        if pose is None:
            raise RuntimeError("当前会话没有指定拍照位，禁止自动回位。")
        if not self.arm_state or not self.arm_state.get("arm_enabled"):
            raise RuntimeError("请先运行第 6.2.1 节初始化机械臂。")
        self.hand_state = None
        arrived = bench.move_to_photo_pose(self.robot, pose)
        self.arm_state["arm_joint"] = arrived
        print("RM65 已回到拍照位，实测 J1–J6 (°)", np.round(np.degrees(arrived), 3))
        self.hand_state = self._enable_and_check_hand(software_zero=True)
        self.home_state = self.hand_state
        print("GaiaHand 已软件回零并张开。")

    def check_wrist_sensor(self):
        self.ready = False
        if self.arm_state is None or not self.arm_state.get("arm_enabled") or self.home_state is None or self.hand_state is None:
            raise RuntimeError("请先完成第 6.2 节的机械臂使能、机械手回零和使能检查")
        from modules.forcesensor import KunweiForceSensor
        ft = KunweiForceSensor(self.controller.serial_port, baudrate=self.controller.sensor_baudrate, timeout=0.5)
        try:
            ft.initialize()
            raw = np.asarray([ft.read() for _ in range(10)], float)
            if raw.shape != (10, 6) or not np.isfinite(raw).all():
                raise RuntimeError("无效的腕部传感器读数")
            print("KWR57 空载原始均值 (N / N·m)", raw.mean(0).round(3))
        finally:
            ft.disconnect()
        self.ready = True

    def normal_weights(self):
        weights, source_name = self.demo_weights(self.video, self.out / "cycle_2d.npz",
                                            self.config.use_demo_pressure, self.config.fixed_little_to_thumb)
        print("法向权重", source_name, "小、无名、中、食、拇 (%)", np.round(weights[::-1]*100, 2))
        return weights

    def verify_sim(self, sim):
        if not bool(sim["touch_triggered"]) or not bool(sim.get("back_triggered", False)):
            raise RuntimeError("预演未通过下降轻触或贴背反力检查")
        if not bool(sim.get("thumb_passed", False)) or not bool(sim.get("thumb_closed_passed", False)):
            raise RuntimeError("预演未通过拇指先接触或合拢后位置检查")
        if not np.array_equal(sim.get("descend_fd_shoulder_n"), self.controller.desired_descend_force_shoulder_n):
            raise RuntimeError("肩部系寻触 Fd 与预演不一致，请重新运行第 7 节")
        if sim.get("thumb_resample_frames") != self.controller.touch_stop_hold_frames:
            raise RuntimeError("缺少停降后的腕力重采复核，请重新运行第 7 节")
        limit = np.where(np.asarray(sim.get("back_advance_m", 0.)) > 0, self.controller.back_search_range_m, self.controller.max_deviation_m)
        if (not np.isfinite(sim["command_joint"]).all()
                or not np.all(sim["deviation_m"] <= limit)
                or not np.all(sim["other_contact_n"] <= .01)):
            raise RuntimeError("预演未通过，请检查轻触、腕部偏移、轨迹和非目标接触")

    def preview(self, source, frame, *, live=False):
        if self.controller.force_primitive_path or self.controller.tactile_four_finger_adapt or frame.get("palmar"):
            raise ValueError("本流程仅支持腕部导纳与手指位置回放")
        if self.controller.max_deviation_m is None or self.controller.normal_follow_limit_m is None:
            raise ValueError("请保留腕部偏移与追距限制")
        folder = self.out / ("runs" if live else "simulation")
        started = perf_counter()
        print("实机起点复核" if live else "预设手型离线预演", "· 同一计划须通过 0 和 +12 mm", flush=True)

        def build_plan(offsets, rejected):
            print(f"候选计划 {len(rejected)+1}，固定拇指落点，筛选四指间隙和连续逆解…", flush=True)
            plan = bench.position_plan(
                source, folder, self.robot, self.config.repeats, self.config.slowdown, read_live=live, thumb_frame=frame,
                height_offsets_mm=offsets, rejected_poses=rejected, **self.approach)
            with np.load(plan) as p:
                print(f"四指抬角 {p['thumb_lift_deg']:g}°，手腕偏航 {p['wrist_yaw_deg']:+g}°，"
                      f"计划下降 {p['descend_motion_s']:.2f} 秒（含停稳 {p['descend_duration_s']:.2f} 秒）")
            return plan

        def simulate(plan, offset):
            t0 = perf_counter()
            # 两次都跑完整柔顺预演，仅回放高度额外计算纯位置对照。
            result = cm.simulate_compliant_dry_run(
                plan, frame, self.controller, vision_z_error_mm=offset, mujoco_contact=True,
                rigid_baseline=(offset == self.vision_error_mm))
            print(f"耗时 {perf_counter()-t0:.1f} s，四指最小间隙 {result['finger_gap_mm']:.2f} mm，"
                  f"停降触发 {result['touch_force_n']:.2f} N，停稳复核 {result['thumb_force_n']:.2f} N，"
                  f"偏移峰值 {result['deviation_m'].max()*1000:.2f} mm，"
                  f"整体法向力峰值 {result['compliant_peak_force_n']:.2f} N", flush=True)
            return result

        plan, log = massage_thumb.preview_with_clearance(
            build_plan, simulate, self.verify_sim,
            height_mm=self.vision_error_mm, live=live)
        with np.load(plan) as p:
            massage_thumb.verify_live_search(p, log, self.approach)
            print(f"计划 {int(p['repeats'])} 周期，单周期 {float(p['period']):.3f} 秒")
            print(f"点云膨胀 {p['cloud_inflation_mm']:g} mm，沿拇指外法向提前 {p['precontact_m']*1000:.1f} mm 转寻触")
            print("肩部系悬停偏置 XYZ (mm)", np.round(p["hover_offset_shoulder_m"]*1000, 2))
            print("基座系悬停偏置 XYZ (mm)", np.round(p["hover_offset_base_m"]*1000, 2))
            print("基座系拇指接触目标 XYZ (mm)", np.round(p["thumb_target_m"]*1000, 1))
            print("基座系指腹中心目标 XYZ (mm)", np.round(p["thumb_pad_target_m"]*1000, 1))
            print("拇指局部外法向", np.round(p["thumb_normal_base"], 3))
        print("寻触期望反力 Fd (N)  肩部系 XYZ", log["descend_fd_shoulder_n"],
              "基座系 XYZ", np.round(log["descend_fd_base_n"], 3))
        for key in ("finger_load_n", "pad_load_n", "on_patch_n", "finger_force_xyz_n"):
            log.pop(key, None)
        for key in ("finger_weights", "finger_normals_base", "raw_normal_base", "raw_tilt_deg", "tilt_deg"):
            if key in frame:
                log[key] = frame[key]
        archive = plan.with_name("mujoco_contact.npz")
        np.savez_compressed(archive, **log)
        summary = "，".join(f"{h:+g} mm 间隙 {gap:.2f} mm" for h, gap in
                            zip(log["checked_heights_mm"], log["checked_gaps_mm"]))
        print(f"双高度通过（{perf_counter()-started:.1f} s）　{summary}，回放 {self.vision_error_mm:g} mm")
        print("预演文件", archive)
        if "desired_wrench" in log:
            down = log["stage"] == cm.bench.STAGE_DESCEND
            seek = np.linalg.norm(log["desired_wrench"][down, :3], axis=1) > 0
            print(f"下降 K {self.controller.stiffness_descend[0]:g} N/m，额外寻触 {seek.sum()*self.controller.dt:.3f} s，"
                  f"停降时法向 Fe {float(log['touch_force_n']):.2f} N")
        if "filtered_back_force_n" in log:
            close = log["stage"] == cm.bench.STAGE_CLOSE
            print(f"贴背反力 {log['filtered_back_force_n'][close][-1]:.2f} N，"
                  f"末帧 K {log['back_stiffness_n_m'][close][-1]:.1f} N/m，"
                  f"目标追加 {1000*log['back_advance_m'][close][-1]:.2f} mm")
        print(f"触发轻触停降 {bool(log['touch_triggered'])}，整体法向力峰值 {log['compliant_peak_force_n']:.2f} N")
        print(f"非目标接触峰值 {log['other_contact_n'].max():.3f} N")
        peak = int(np.argmax(log["deviation_m"]))
        print(f"腕部偏移峰值 {1000*log['deviation_m'][peak]:.2f} mm · {log['stage'][peak]}，"
              f"常规偏移上限 {1000*self.controller.max_deviation_m:.0f} mm，下降寻触上限 {1000*self.controller.normal_follow_limit_m:g} mm，合拢后贴背搜索半径 {100*self.controller.back_search_range_m:g} cm")
        cm.plot_compliant_run(log, title="假人仿真 · 腕部整体受力与导纳偏移")
        plt.show()
        return plan, archive


    def show_sim(self, archive, speed=3.):
        subprocess.run([sys.executable, str(self.root / "scripts/view_compliant_contact.py"),
                        str(archive), "--speed", str(speed)], cwd=self.root, check=True)

    def replay(self, speed=6.):
        if self.offline_sim is None or not self.offline_sim.is_file():
            raise RuntimeError("请先运行第 7 节并通过双高度预演")
        self.show_sim(self.offline_sim, speed)

    def settings_key(self):
        return repr((self.config, self.task, self.robot, self.controller, self.approach, self.vision_error_mm))

    def preview_files(self):
        paths = (self.motion_path, self.hand_eye, cm.DEFAULT_GRAVITY_CAL, self.live_source, self.live_plan, self.live_sim, self.snapshot)
        if self.config.use_demo_pressure:
            pressure = self.video / "demo_pressure.npz"
            glove = self.video / "glove_raw.jsonl"
            if pressure.is_file():
                paths += (pressure,)
            elif glove.is_file():
                paths += tuple(p for p in (glove, self.video / "camera_A.csv", self.out / "cycle_2d.npz") if p.is_file())
        return paths

    def review_live_plan(self):
        self.live_preview = None
        if not self.ready:
            raise RuntimeError("腕部六维力自检未通过，请重新运行第 7 节")
        with np.load(self.live_plan) as plan, np.load(self.live_sim) as sim:
            with np.load(self.snapshot) as shot:
                bench.check_photo_pose(np.degrees(shot["joint"]), plan["start"][:6])
            if self.config.photo_joint_deg is not None:
                bench.check_photo_pose(self.config.photo_joint_deg, plan["start"][:6])
            self.verify_sim(sim)
            massage_thumb.verify_live_search(plan, sim, self.approach)
            if self.config.use_neck_guard:
                massage_thumb.verify_neck_search(sim)
            if not bool(plan["live_start"]) or str(plan["source_sha"]) != bench.digest(self.live_source):
                raise RuntimeError("预演与本次现场起点或定位文件不匹配")
        # 回放前记录本次计划，回放中断或文件变化时不发放执行许可。
        preview_key = self.settings_key()
        preview_hashes = {p: bench.digest(p) for p in self.preview_files()}
        print("双高度复核完成。请核对 MuJoCo 回放，关闭窗口后本格才会结束。", flush=True)
        self.show_sim(self.live_sim)
        if (preview_key != self.settings_key() or tuple(preview_hashes) != self.preview_files()
                or any(bench.digest(p) != sha for p, sha in preview_hashes.items())):
            raise RuntimeError("回放期间参数或文件已修改，请重新预演")
        self.live_preview = preview_key, preview_hashes


    def _capture(self, folder):
        if not self.arm_state.get("arm_enabled"):
            raise RuntimeError("机械臂初始化未完成，请先检查第 6.2.1 节。")
        pose = self._checked_pose()
        self.check_wrist_sensor()
        from IPython.display import Image

        folder.mkdir(parents=True, exist_ok=True)
        if pose is not None:
            self.arm_state["arm_joint"] = bench.move_to_photo_pose(
                self.robot, pose, start_joint=self.arm_state["arm_joint"])
            print("RM65 已停稳，实测 J1–J6 (°)", np.round(np.degrees(self.arm_state["arm_joint"]), 3))
        else:
            print("原位拍照，不移动机械臂。")
        self.snapshot = folder / datetime.now().strftime("observation_%Y%m%d_%H%M%S_%f.npz")
        subprocess.run([sys.executable, str(self.root / "scripts/massage_shoulder_capture.py"), str(self.snapshot),
                        "--host", self.robot["robot_host"], "--port", str(self.robot["robot_port"])],
                       cwd=self.root, check=True)
        with np.load(self.snapshot) as shot:
            print("本次拍照实测 J1–J6 (°)", np.round(np.degrees(shot["joint"]), 3))
            if pose is not None:
                bench.check_photo_pose(pose, shot["joint"])
        print("本次 RGB-D 与关节位姿", self.snapshot)
        hashes = (bench.digest(self.snapshot), bench.digest(self.hand_eye))
        image_path = None

        def display_shoulders(loc):
            nonlocal image_path
            image_path = self.localize.draw_shoulder_image(self.snapshot, loc)
            display(Image(filename=str(image_path), width=900))
            print("双肩识别图", image_path)
            if (not self.snapshot.is_file() or not self.hand_eye.is_file()
                    or (bench.digest(self.snapshot), bench.digest(self.hand_eye)) != hashes):
                raise RuntimeError("采集文件或手眼标定已变化，请重新运行第 7 节")

        try:
            source = self.localize.save_cycle(self.motion_path, self.snapshot, self.hand_eye, folder, on_located=display_shoulders, refine_geometry=True)
        except ValueError:
            if image_path is None:  # 逆解失败时保留已显示的三维定位图
                self.localize.plot_snapshot_overlay(self.snapshot)
            raise

        return source, hashes

    def prepare(self):
        """Section 7. Clear permissions first, including when loading or capture fails."""
        self._clear_preview()
        if self.motion_digest is None or bench.digest(self.motion_path) != self.motion_digest:
            raise RuntimeError("请先运行第 6 节生成本次示教的重定向轨迹")
        self.localize, self.demo_weights = notebook_setup.refresh_surface_modules(self.root)
        from . import shoulder_geometry, physics, contact_sim
        for module in (shoulder_geometry, physics, contact_sim, bench, massage_thumb, cm):
            importlib.reload(module)
        self.controller = self.config.controller()
        self.approach = self.config.approach()
        self.vision_error_mm = 0. if self.arm_state is not None else 12.
        folder = self.out / "localization"
        if self.arm_state is not None:
            source, hashes = self._capture(folder)
        else:
            print("使用历史定位", self.saved_target)
            source = self.localize.save_cycle_from_json(self.motion_path, self.saved_target, folder)
            self.localize.plot_pose_overlay(source)

        frame = self.localize.estimate_surface_frame(
            source, radius_m=0.05, max_tilt_deg=None, finger_weights=self.normal_weights())
        if not self.config.use_neck_guard:
            frame.pop("neck_guard_base_m", None)
        print("基座系双肩 XYZ (mm)，依次为参照肩和目标右肩")
        print(np.round(frame["shoulders_base_m"] * 1000, 1))
        print("法向来源", "点云 PCA" if frame["used_cloud"] else "肩系 +Z", frame["reason"])
        self.localize.plot_surface_frame(frame)
        plt.show()
        if self.arm_state is not None and not frame["used_cloud"]:
            raise RuntimeError("本次点云无法可靠估计肩面法向，请调整视野后重新运行第 7 节")
        self.located, self.surface = source, frame
        print("迁移轨迹", self.located)

        if self.arm_state is None:
            self.offline_plan, self.offline_sim = self.preview(self.located, self.surface)
            print("离线预演完成，可运行第 8 节回放。")
        else:
            self.live_source = self.located
            self.live_plan, self.live_sim = self.preview(self.live_source, self.surface, live=True)
            if (bench.digest(self.snapshot), bench.digest(self.hand_eye)) != hashes:
                raise RuntimeError("预演期间采集文件或手眼标定已变化，请重新运行第 7 节")
            self.review_live_plan()
            self.offline_sim = self.live_sim  # 第 8 节只回放这一份已核验的仿真
            print("预演通过。第 8 节可跳过。核对现场后运行第 9 节将直接启动实机按揉。")

    def execute(self):
        """Section 9. Revalidate the reviewed files before starting the isolated worker."""
        self.run = None
        # 实机动作。运行本格将连续执行悬停、下降、合拢、按揉。
        if self.live_preview is None:
            raise RuntimeError("没有可用的现场预演，请先运行第 7 节")

        if not self.ready:
            self.check_wrist_sensor()

        if not hasattr(massage_thumb, "verify_neck_search"):
            raise RuntimeError("旧预演缺少肩部区域避碰检查，请重新运行第 7 节")
        if ("cloud_inflation_mm" not in self.approach
                or not hasattr(massage_thumb, "CloudLayer")):
            raise RuntimeError("旧预演缺少点云膨胀层，请重新运行第 7 节")
        if ("descend_speed_scale" not in self.approach
                or not hasattr(massage_thumb, "REQUIRED_HEIGHTS_MM")):
            raise RuntimeError("旧预演缺少双高度或停降复核，请重新运行第 7 节")

        if getattr(self.controller, "thumb_tolerance_m", None) is None:
            raise RuntimeError("旧计划没有拇指目标，请加载更新后的第 7 节")
        if getattr(self.controller, "desired_descend_force_shoulder_n", None) is None:
            raise RuntimeError("请运行更新后的第 7 节，验证肩部系寻触 Fd")
        key, digests = self.live_preview
        if (key != self.settings_key() or tuple(digests) != self.preview_files()
                or any(bench.digest(p) != sha for p, sha in digests.items())):
            raise RuntimeError("预演后参数或文件已修改，请重新预演")
        with np.load(self.live_plan) as plan:
            hover_xyz = np.asarray(self.approach.get("hover_offset_shoulder_m", ()), float)
            if (hover_xyz.shape != (3,) or "hover_offset_shoulder_m" not in plan
                    or "hover_offset_base_m" not in plan or "T_base_shoulder" not in plan
                    or not np.array_equal(plan["hover_offset_shoulder_m"], hover_xyz)
                    or not np.allclose(plan["hover_offset_base_m"], plan["T_base_shoulder"][:3, :3] @ hover_xyz,
                                       atol=1e-9, rtol=0)):
                raise RuntimeError("肩部系悬停偏置与配置不一致，请重新运行第 7 节")
            with np.load(self.live_sim) as checked_sim:
                massage_thumb.verify_live_search(plan, checked_sim, self.approach)
                if self.config.use_neck_guard:
                    massage_thumb.verify_neck_search(checked_sim)
            if "thumb_target_m" not in plan:
                raise RuntimeError("旧计划缺少拇指目标，请重跑第 7 节")
            thumb_target = plan["thumb_target_m"]
            if (not bool(plan["live_start"]) or bool(plan["palmar"])
                    or str(plan["source_sha"]) != digests[self.live_source]):
                raise RuntimeError("禁止使用离线或不匹配的现场计划")
        checked_surface = self.localize.estimate_surface_frame(
            self.live_source, radius_m=.05, max_tilt_deg=None, finger_weights=self.normal_weights())
        if not self.config.use_neck_guard:
            checked_surface.pop("neck_guard_base_m", None)
        if not checked_surface["used_cloud"]:
            raise RuntimeError("无法复现预演点云法向")
        with np.load(self.live_sim) as sim:
            self.verify_sim(sim)
            if "thumb_target_m" not in sim or not np.allclose(sim["thumb_target_m"], thumb_target, rtol=0, atol=1e-8):
                raise RuntimeError("拇指目标与现场预演不一致，请重新预演")
            if getattr(self.controller, "back_soften_s", None) is None or not bool(sim.get("back_triggered", False)):
                raise RuntimeError("缺少贴背反力验证，请重新运行第 7 节")
            if not np.allclose(sim["normal_base"], checked_surface["normal_base"], atol=1e-8, rtol=0):
                raise RuntimeError("控制法向与第 7 节预演不同，请重新预演")
            if "finger_weights" in sim and not np.allclose(sim["finger_weights"], checked_surface["finger_weights"]):
                raise RuntimeError("五指权重已变化，请重新预演")

        # 保留已验证的计划。执行器在启动伺服前检查两台设备的实际起点。
        from scripts.compliant_worker import execute_in_process
        self.run = execute_in_process(
            self.live_plan, cm.DEFAULT_GRAVITY_CAL, checked_surface, self.robot, self.controller,
            digests=digests,
        )
        print("执行日志", self.run)
