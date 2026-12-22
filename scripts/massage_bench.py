"""TG629-L instrumentation and measured-start RM65/GaiaHand mannequin replay."""

import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import numpy as np
import replay_rm65_gaia_hardware as hw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from modules.algorithm.geometry import check_SE3
from modules.algorithm.kinematics import RM65Kinematics
from modules.massage.bench import HAND_NAMES, make_plan, load_cycle
from modules.massage.primitive import ROOT, top_two
from modules.sim_teleop.streams import SubprocessSource, validate_adc

CAPTURE = Path.home() / "文档/Hand_Motion/.venvs/capture/bin/python"
FINGERS = ("thumb", "index", "middle", "ring", "little")
ORDER = np.array([4, 3, 2, 1, 0])
MAX_AGE = 0.1
STAGE_HOVER = "Hover above"
STAGE_DESCEND = "Descend to start"
STAGE_CLOSE = hw.HAND_CLOSE_STAGE
STAGE_MASSAGE = "Massage cycles"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Sleeves:
    def __init__(self, address=None):
        cmd = [CAPTURE, "-u", ROOT / "scripts/massage_sleeves.py", "--name", "TG629-L"]
        if address:
            cmd.extend(["--address", address])
        self.source = SubprocessSource(cmd, on_message=self.ingest)
        self.samples = []
        self.baseline = None
        self.limit = None
        self.fault = None

    def ingest(self, message):
        if message["kind"] != "glove":
            return
        stamp = message["received_ns"]
        raw = validate_adc(message["data"]["adc"])
        # Keep every validated packet, including those sharing a BLE notification.
        self.samples.append((stamp, raw))
        if self.baseline is not None:
            delta = (raw - self.baseline)[ORDER]
            if np.any(delta.max(1) >= self.limit):
                self.fault = "指套单点 ADC 增量达到停机阈值"
            if len(self.samples) > 1 and stamp - self.samples[-2][0] > MAX_AGE * 1e9:
                self.fault = "指套连续数据间隔过长"

    def check(self):
        if self.fault:
            raise RuntimeError(self.fault)
        if (
            self.source.reader_error
            or self.source.protocol_errors
            or self.source.process.poll() is not None
        ):
            raise RuntimeError("指套采集进程或数据协议异常")
        if (
            not self.samples
            or not 0 <= time.monotonic_ns() - self.samples[-1][0] <= MAX_AGE * 1e9
        ):
            raise RuntimeError("TG629-L 数据过期或缺失")

    def connect(self, stack):
        stack.enter_context(self.source)
        deadline = time.monotonic() + 20
        while (
            not self.samples
            and time.monotonic() < deadline
            and self.source.process.poll() is None
        ):
            time.sleep(0.05)
        self.check()

    def collect(self, seconds):
        start = len(self.samples)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check()
            time.sleep(0.02)
        part = self.samples[start:]
        if len(part) < 20:
            raise RuntimeError("有效触觉帧不足")
        return np.stack([a for _, a in part])


def _validate_sleeve_calibration(cal):
    if not cal.get("valid", True) or str(cal.get("device", "TG629-L")) != "TG629-L":
        raise ValueError("标定未通过或设备型号不匹配")
    if not np.array_equal(cal["order"], ORDER):
        raise ValueError("指套通道顺序不匹配")
    for key, shape in (("baseline", (5, 9)), ("noise", (5,)), ("response", (5, 5))):
        values = cal[key]
        if values.shape != shape or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"指套标定 {key} 无效")
    response = cal["response"]
    if (not np.array_equal(response.argmax(1), np.arange(5))
            or np.any(response.diagonal() <= np.maximum(3 * cal["noise"], 5))):
        raise ValueError("指套映射错误或响应过低")


def aggregate_sleeve_calibrations(folder, address):
    """Combine successful 4.3 sessions, giving each session equal weight."""
    folder = Path(folder)
    sources = []
    values = {"baseline": [], "noise": [], "response": []}
    legacy = 0
    for path in sorted(folder.glob("tg629_cal_*.npz")):
        try:
            with np.load(path) as cal:
                if not cal["valid"] or str(cal["device"]) != "TG629-L":
                    continue
                recorded = str(cal["address"])
                if recorded and recorded.upper() != (address or "").upper():
                    continue
                _validate_sleeve_calibration(cal)
                session = {key: cal[key] for key in values}
        except (KeyError, ValueError, OSError) as exc:
            print(f"跳过 {path.name}，{exc}")
            continue
        sources.append(path.name)
        legacy += int(not recorded)
        for key, rows in values.items():
            rows.append(session[key])
    if not sources:
        raise ValueError("没有可用的历史标定，请检查设备地址或开启现场标定")
    if legacy:
        print(f"包含 {legacy} 份未记录蓝牙地址的旧标定，按同一套 TG629-L 处理")
    result = {key: np.median(rows, axis=0) for key, rows in values.items()}
    result.update(order=ORDER, address=address or "", device="TG629-L", valid=True, sources=sources)
    _validate_sleeve_calibration(result)
    output = folder / datetime.now().strftime("tg629_median_%Y%m%d_%H%M%S_%f.npz")
    np.savez_compressed(output, **result)
    print(f"已合并 {len(sources)} 份标定，拇食中无小响应中位数 ΔADC", result["response"].diagonal())
    return output


class PadSleeves:
    """TG629-L responses in Gaia order. No ADC-to-newton conversion."""

    def __init__(self, calibration, limit):
        if calibration is None or limit is None:
            raise ValueError("指腹模式必须提供 TG629-L 标定和五指单点 ADC 停机阈值")
        with np.load(calibration) as cal:
            _validate_sleeve_calibration(cal)
            self.zero = cal["baseline"].astype(float)
            self.limit = np.asarray(limit, float)
            noise, response = cal["noise"], cal["response"]
            self.address = str(cal["address"]) or None
            if self.limit.shape != (5,) or not np.isfinite(self.limit).all():
                raise ValueError("五指停机阈值无效")
            self.floor = np.maximum(3 * noise, 5)
            self.scale = response.diagonal()
            if (np.any(self.scale <= self.floor) or np.any(self.limit <= self.floor)
                    or np.any(self.limit >= 65535 - self.zero[ORDER].max(1))):
                raise ValueError("指套响应或停机阈值落在噪声或量程之外")
        self.reader = Sleeves(self.address)
        self.last_contact = None
        self.first_contact = None
        self.tracking = False

    def connect(self, stack, *, max_drift_adc=150.0):
        self.reader.connect(stack)
        self.reader.limit = self.limit
        self.reader.baseline = self.zero
        rest = self.reader.collect(.5)
        live_zero = np.median(rest, axis=0)
        drift = abs(live_zero - self.zero)[ORDER].max(1)
        drift_limit = np.minimum(np.maximum(float(max_drift_adc), 0.35 * self.scale), 0.5 * self.limit)
        if np.any(drift > drift_limit):
            raise RuntimeError(
                f"指套空载基线漂移过大或已有接触，请检查空载状态或重新标定"
                f"（拇食中无小漂移 {np.round(drift, 1).tolist()} ADC，"
                f"允许上限 {np.round(drift_limit, 1).tolist()} ADC）"
            )
        if np.any(self.limit >= 65535 - live_zero[ORDER].max(1)):
            raise RuntimeError("指套当前空载基线过高，停机阈值超出 ADC 量程")
        self.zero = live_zero.astype(float)
        self.reader.baseline = self.zero
        print(
            f"指套空载自动归零完成（相对标定漂移 {np.round(drift, 1).tolist()} ADC，"
            f"上限 {np.round(drift_limit, 1).tolist()} ADC）",
            flush=True,
        )

    def read(self):
        self.reader.check()
        stamp, raw = self.reader.samples[-1]
        delta = (raw-self.zero)[ORDER]
        if np.any(delta.max(1) >= self.limit):
            raise RuntimeError("指套单点 ADC 增量达到停机阈值")
        strength = np.maximum(0., top_two(delta)-self.floor) / (self.scale-self.floor)
        if strength[0] > 0 and np.any(strength[1:] > 0):
            if self.first_contact is None:
                self.first_contact = stamp
            self.last_contact = stamp
        else:
            self.first_contact = None
            if self.tracking and stamp-self.last_contact > 250_000_000:
                raise RuntimeError("指套双面响应持续丢失，停止按揉")
        return strength

    def require_contact(self):
        self.read()
        if self.first_contact is None or self.last_contact-self.first_contact < 100_000_000:
            raise RuntimeError("合拢结束时未持续检测到拇指和至少一根其他手指的响应，禁止进入按摩")
        self.tracking = True


def calibrate(path, address=None):
    reader = Sleeves(address)
    ranges = []

    def collect(seconds):
        start = len(reader.samples)
        block = reader.collect(seconds)
        ranges.append((start, start + len(block)))
        return block

    with ExitStack() as stack:
        reader.connect(stack)
        input("保持当前手型，五指完全离开假人，按回车采集空载基线。")
        rest = collect(2)
        zero = np.median(rest, axis=0)
        noise = np.percentile(np.abs(rest - zero), 99, axis=0)[ORDER].max(1)
        response = []
        for j, name in enumerate(("拇", "食", "中", "无名", "小")):
            input(f"轻按 Gaia {name}指的触觉区，保持其余手指空载，按回车并维持 1 秒。")
            delta = collect(1) - zero
            observed = np.median(top_two(delta[:, ORDER]), axis=0)
            print(name, "指，Gaia 顺序的 Top2 增量", observed.round(1))
            if observed.argmax() != j or observed[j] <= max(3 * noise[j], 5):
                raise ValueError("反序映射或响应不符合预期，检查指套与通道")
            response.append(observed)
        input("松开所有指套，回车复查空载。")
        last = collect(1.0)
        if np.any(
            np.abs(np.median(last, axis=0) - zero)[ORDER].max(1)
            > np.maximum(5 * noise, 30)
        ):
            raise ValueError("基线漂移，请重新测量")
    # Keep the transitions between prompts, too. Ranges refer to the saved trace.
    first = ranges[0][0]
    samples = reader.samples[first:ranges[-1][1]]
    np.savez_compressed(
        path,
        received_ns=np.array([stamp for stamp, _ in samples], dtype=np.int64),
        raw_adc=np.stack([raw for _, raw in samples]),
        calibration_ranges=np.asarray(ranges) - first,
        device="TG629-L",
        baseline=zero,
        noise=noise,
        response=response,
        order=ORDER,
        address=address or "",
    )
    print("空载噪声 P99，各指最高单点", noise.round(1), "ADC")


def plan_file(skill_file, path, config, amplitude, slowdown, repeats):
    skill = dict(np.load(skill_file))
    cycle = load_cycle(Path(skill_file).with_name("cycle_ik.npz"), skill, slowdown)
    model = hw.load_model()
    with ExitStack() as stack:
        arm, hand = hw.devices(stack, config, read_only=True)
        if tuple(hand.joint_names) != HAND_NAMES:
            raise ValueError("关节顺序不匹配")
        hw.prepare_hand(hand, allow_enable=False)
        limits = np.asarray(hand.get_joint_limits())
        initial = hw.normalize_hand_start(
            model, HAND_NAMES, hand_dev_pos := hand.get_joint_positions(), limits,
            tolerance=np.deg2rad(1.0),
        )
        start = np.r_[hw.stationary_joint(arm), initial]
        hw.check_start(hand_dev_pos, initial, 0.04, "GaiaHand")
    action = make_plan(
        model, skill, start, limits, amplitude, slowdown, repeats, cycle=cycle
    )
    hw.check_trajectory(action["time_s"], action["qpos"], model, HAND_NAMES, limits)
    np.savez(
        path,
        **action,
        config=json.dumps(config),
        repeats=repeats,
        amplitude=amplitude,
        model_sha=digest(hw.replay.MODEL),
        source_sha=digest(skill_file),
    )


def save_log(out, samples, clock, action_phases, zero, limit, status):
    # Both the capture worker and the control process use Linux CLOCK_MONOTONIC.
    stamps = np.array([s for s, _ in samples], dtype=np.int64)
    raw = np.array([a for _, a in samples]).reshape(-1, 5, 9)
    relative = top_two((raw - zero)[:, ORDER])
    np.savez_compressed(
        out / "adc.npz",
        received_ns=stamps,
        raw_adc=raw,
        gaia_adc=raw[:, ORDER],
        baseline_raw=zero,
        gaia_top2_delta_adc=relative,
        order=ORDER,
        servo_tick_ns=clock,
        limit_adc=limit,
        status=status,
    )
    with (out / "force.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "received_ns",
                "time_s",
                "servo_tick",
                "phase",
                *[n + "_delta_adc" for n in FINGERS],
                *[f"raw_{k:02d}" for k in range(1, 46)],
            ]
        )
        index = np.searchsorted(clock, stamps, side="right") - 1
        for stamp, adc, load, k in zip(stamps, raw, relative, index):
            active = 0 <= k < len(clock) and stamp <= clock[-1]
            writer.writerow(
                [
                    stamp,
                    (stamp - clock[0]) * 1e-9 if len(clock) else "",
                    k if active else "",
                    action_phases[k] if active and k < len(action_phases) else "",
                    *load,
                    *adc.astype(int).ravel(),
                ]
            )


def initialize_hardware(
    config,
    *,
    enable_arm=True,
    move_arm_to_pose=False,
    arm_pose_file=None,
    hand_home=False,
    hand_enable=True,
    hand_zero_open=True,
    confirm=input,
):
    """Check, optionally move/home, and enable RM65-B and GaiaHand20 in one step."""
    arm_state = initialize_arm(
        config, enable_arm=enable_arm, move_arm_to_pose=move_arm_to_pose,
        arm_pose_file=arm_pose_file, confirm=confirm,
    )
    hand_state = initialize_hand(
        config, hand_home=hand_home, hand_enable=hand_enable,
        hand_zero_open=hand_zero_open, confirm=confirm,
    )
    return {**arm_state, **hand_state}


def initialize_arm(config, *, enable_arm=True, move_arm_to_pose=False,
                   arm_pose_file=None, arm_joint_deg=None, confirm=input, confirm_move=True):
    """Initialize RM65. confirm_move=False skips only the return-to-pose prompt."""
    arm_cfg = dict(
        robot_host=config["robot_host"],
        robot_port=config["robot_port"],
        tool=config["tool"],
    )
    with ExitStack() as stack:
        arm = hw.connect_arm(stack, config, read_only=False)
        arm_joints = hw.stationary_joint(arm)
        if move_arm_to_pose:
            if arm_joint_deg is not None:
                target = _photo_target_rad(arm_joint_deg)
            elif arm_pose_file is not None:
                target = hw.load_start_pose(Path(arm_pose_file), arm_cfg)
            else:
                raise ValueError("启用机械臂回位时必须指定 arm_joint_deg 或 arm_pose_file")
            if np.max(np.abs(arm_joints - target)) > hw.START_TOLERANCE:
                if not arm.is_enabled():
                    if not enable_arm:
                        raise ValueError("机械臂未使能，无法执行回位")
                    if confirm is not None and confirm("确认 RM65 周围安全后按回车上使能（输入 n 取消）：").strip().lower() == "n":
                        raise RuntimeError("已取消机械臂上使能")
                    arm.enable()
                if (confirm_move and confirm is not None
                        and confirm("确认 RM65 空载且回位路径全程净空，输入「回位」执行 10% MoveJ：").strip() != "回位"):
                    raise RuntimeError("已取消机械臂回位")
                arm.move_joint(target, move_velocity=hw.START_MOVE_VELOCITY)
                arm_joints = hw.wait_for_arm_at_start(arm, target)
                hw.check_fixed_start(arm_joints, target)
        elif enable_arm and not arm.is_enabled():
            if confirm is not None and confirm("确认 RM65 周围安全后按回车上使能六轴（输入 n 取消）：").strip().lower() == "n":
                raise RuntimeError("已取消机械臂上使能")
            arm.enable()
        arm_enabled = bool(arm.is_enabled())
        arm_joints = hw.stationary_joint(arm)
    print(
        f"RM65-B 初始化：{'已使能' if arm_enabled else '未使能'}，当前六轴 (°) {np.round(np.degrees(arm_joints), 2)}",
        flush=True,
    )

    return dict(arm_enabled=arm_enabled, arm_joint=arm_joints)


# Match the per-joint stability threshold used by massage_shoulder_capture.
PHOTO_TOLERANCE_RAD = .002


def _photo_target_rad(joint_deg):
    values = np.asarray(joint_deg, dtype=object)
    if values.shape != (6,) or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
        for v in values
    ):
        raise ValueError("PHOTO_JOINT_DEG 须按 J1 至 J6 填写六个角度，单位为度")
    target = np.deg2rad(values.astype(float))
    hw.check_limits(target[None], RM65Kinematics("RM65-B").joint_limits, "拍照位", joint_names=hw.ARM_NAMES)
    return target


def check_photo_pose(joint_deg, actual_rad):
    """Compare the requested photo pose with measured joints, without wrapping J6."""
    hw.check_error(actual_rad, _photo_target_rad(joint_deg), PHOTO_TOLERANCE_RAD,
                   "RM65 实测关节角与拍照位不符，请核对第 1 节的 PHOTO_JOINT_DEG 和实际位置。")


def move_to_photo_pose(config, joint_deg, *, start_joint=None):
    """Move an enabled, idle RM65 directly to the verified photo pose."""
    target = _photo_target_rad(joint_deg)
    with ExitStack() as stack:
        arm = hw.connect_arm(stack, config, read_only=False)
        if not arm.is_enabled():
            raise RuntimeError("RM65 未使能，请先完成第 6.2.1 节")
        actual = hw.stationary_joint(arm)
        if np.max(np.abs(actual - target)) > PHOTO_TOLERANCE_RAD:
            if start_joint is not None:
                hw.check_start(actual, np.asarray(start_joint, float), hw.START_TOLERANCE, "RM65")
            print(f"RM65 以 {hw.START_MOVE_VELOCITY}% MoveJ 前往拍照位 (°)",
                  np.round(np.degrees(target), 3), flush=True)
            arm.move_joint(target, move_velocity=hw.START_MOVE_VELOCITY)
            actual = hw.wait_for_arm_at_start(arm, target)
        check_photo_pose(joint_deg, actual)
    return actual


def initialize_hand(config, *, hand_home=False, hand_enable=True,
                    hand_zero_open=True, confirm=input):
    """Initialize only GaiaHand. A dedicated UI action can supply confirm=None."""
    with ExitStack() as stack:
        hand = hw.connect_hand(stack, config["hand_port"], state_timeout=2.0)
        if tuple(hand.joint_names) != HAND_NAMES:
            raise ValueError("GaiaHand 关节顺序不匹配")
        statuses = hand.get_motor_statuses()
        faults = {i: s["error_code"] for i, s in statuses.items() if s["error_code"] != 0}
        if faults or len(statuses) != 16:
            raise ValueError(f"GaiaHand 电机异常：反馈 {len(statuses)}/16，故障 {faults}")
        confirmed_motion = False
        if hand_home:
            if confirm is not None and confirm("确认 GaiaHand 空载且手指周围无干涉，输入「回零」执行硬件机械回零：").strip() != "回零":
                raise RuntimeError("已取消机械手硬件回零")
            confirmed_motion = True
            hw.home_hand_and_wait(hand, hw.HAND_HOME_WAIT, hw.HAND_HOME_SETTLE_TIMEOUT)
            statuses = hand.get_motor_statuses()
        pending = [i for i, s in statuses.items() if s["fsm_state"] != 7]
        if hand_enable and pending:
            if not confirmed_motion and confirm is not None and confirm(
                f"GaiaHand 有 {len(pending)} 个电机未使能，确认手指周围无干涉后按回车上使能（输入 n 取消）："
            ).strip().lower() == "n":
                raise RuntimeError("已取消机械手上使能")
            hw.prepare_hand(hand, allow_enable=True)
            hand_joints = hw.wait_for_hand_to_settle(
                hand, hw.HAND_HOME_SETTLE_TIMEOUT, phase="使能后"
            )
            statuses = hand.get_motor_statuses()
        else:
            hand_joints = np.asarray(hand.get_joint_positions())
        enabled_count = sum(1 for s in statuses.values() if s["fsm_state"] == 7)
        if (
            hand_zero_open
            and enabled_count == 16
            and np.max(np.abs(hand_joints)) > hw.HAND_ZERO_TOLERANCE
        ):
            if not confirmed_motion and confirm is not None and confirm(
                f"GaiaHand 当前最大偏移 {np.degrees(np.max(np.abs(hand_joints))):.2f}°，"
                "确认无干涉后按回车软件回零张开到 0°（输入 n 跳过）："
            ).strip().lower() == "n":
                print("已跳过机械手软件回零。", flush=True)
            else:
                print("发送 GaiaHand 软件回零，等待张开到 0°。", flush=True)
                hand.software_zero()
                deadline = time.monotonic() + hw.HAND_SOFTWARE_ZERO_TIMEOUT
                prev_ok = False
                while time.monotonic() < deadline:
                    q_cur = np.asarray(hand.get_joint_positions())
                    near_zero = np.max(np.abs(q_cur)) <= hw.HAND_ZERO_TOLERANCE
                    if near_zero and prev_ok:
                        hand_joints = q_cur
                        break
                    prev_ok = near_zero
                    time.sleep(0.15)
                else:
                    raise TimeoutError("GaiaHand 软件回零张开超时，请检查手指是否受阻。")
        print(
            f"GaiaHand 初始化：{enabled_count}/16 轴已使能，最大偏离 0° {np.degrees(np.max(np.abs(hand_joints))):.2f}°",
            flush=True,
        )
    return dict(hand_enabled=enabled_count, hand_joint=hand_joints)


def _follow_staged_massage(
    arm,
    hand,
    cfg,
    action,
    columns,
    monitors,
    *,
    stages="all",
    pause_at_hover=False,
    confirm=input,
    before_stage2=None,
):
    if stages not in ("all", "approach", "massage"):
        raise ValueError("stages 必须是 'all'、'approach' 或 'massage'")
    stage = action["stage"]
    descend_frames = np.flatnonzero(stage == STAGE_DESCEND)
    close_frames = np.flatnonzero(stage == STAGE_CLOSE)
    massage_frames = np.flatnonzero(stage == STAGE_MASSAGE)
    if not (descend_frames.size and close_frames.size and massage_frames.size):
        raise ValueError("分段按摩计划缺少必要阶段边界。")
    descend_idx = int(descend_frames[0])
    close_idx = int(close_frames[0])
    massage_idx = int(massage_frames[0])
    if (
        not 0 < descend_idx < close_idx < massage_idx
        or descend_idx % hw.HAND_STRIDE
        or close_idx % hw.HAND_STRIDE
        or massage_idx % hw.HAND_STRIDE
    ):
        raise ValueError("分段按摩计划边界未按机械手周期对齐。")

    if stages in ("all", "approach"):
        print("过程 1/4：RM65 移动至基元初始位置上方悬停（GaiaHand 保持张开）。", flush=True)
        seg1 = dict(
            action,
            time_s=np.arange(descend_idx + 1) * hw.ARM_PERIOD,
            qpos=action["qpos"][: descend_idx + 1],
            stage=stage[: descend_idx + 1],
        )
        hw.follow(
            arm,
            hand,
            cfg,
            seg1,
            columns,
            8089,
            command_only=True,
            arm_only=True,
            before_servo=monitors[0],
        )
        if pause_at_hover:
            reply = confirm(
                "已停在基元上方悬停位（手处于张开状态），确认对位无误后按回车下降至基元初始位置（输入 q 中止）："
            )
            if reply.strip().lower() == "q":
                raise RuntimeError("用户在上方悬停处中止执行")
        if before_stage2 is not None:
            before_stage2()

        print("过程 2/4：RM65 从上方下降到达基元初始位置（GaiaHand 保持张开）。", flush=True)
        seg2 = dict(
            action,
            time_s=np.arange(close_idx - descend_idx + 1) * hw.ARM_PERIOD,
            qpos=action["qpos"][descend_idx : close_idx + 1],
            stage=stage[descend_idx : close_idx + 1],
        )
        hw.follow(
            arm,
            hand,
            cfg,
            seg2,
            columns,
            8089,
            command_only=True,
            arm_only=True,
            before_servo=monitors[1],
        )

    if stages in ("all", "massage"):
        print("过程 3/4：RM65 已停稳在基元初始位置，GaiaHand 合拢到基元初始手型。", flush=True)
        period = hw.ARM_PERIOD * hw.HAND_STRIDE
        for frame in range(close_idx + hw.HAND_STRIDE, massage_idx + 1, hw.HAND_STRIDE):
            started = time.monotonic()
            monitors[2](frame - close_idx, float(action["time_s"][frame]))
            hand.move_joints(action["qpos"][frame, columns[1]], use_broadcast=True)
            hand.wait_commands(timeout=0.06)
            time.sleep(max(0.0, started + period - time.monotonic()))
        hw.check_hand_tracking(
            hand,
            action["qpos"][massage_idx, columns[1]],
            hw.HAND_CLOSE_TRACKING_TOLERANCE,
            elapsed=float(action["time_s"][massage_idx]),
            stage="合拢终点",
        )

        repeats = int(action["repeats"]) if "repeats" in action else 1
        print(f"过程 4/4：开始重复执行按摩基元（{repeats} 周期）。", flush=True)
        seg4 = dict(
            action,
            time_s=np.arange(len(stage) - massage_idx) * hw.ARM_PERIOD,
            qpos=action["qpos"][massage_idx:],
            stage=stage[massage_idx:],
        )
        hw.follow(
            arm,
            hand,
            cfg,
            seg4,
            columns,
            8089,
            command_only=True,
            before_servo=monitors[3],
            hand_start_tolerance=max(hw.HAND_CLOSE_TRACKING_TOLERANCE, 0.12),
            verify_hand_midway=False,
        )


def execute(
    path,
    calibration=None,
    approval=None,
    limit=None,
    *,
    stages="all",
    use_sleeves=True,
    pause_at_hover=False,
    confirm=input,
):
    action = dict(np.load(path))
    if approval is not None:
        if "source_path" in action and digest(str(action["source_path"])) != str(
            action["source_sha"]
        ):
            raise ValueError("运动基元已变化，请重新生成位置计划并预览")
        if "source_path" in action:
            with np.load(str(action["source_path"])) as cycle:
                if "inputs" in cycle:
                    for file, sha in zip(cycle["inputs"], cycle["input_sha"], strict=True):
                        if digest(str(file)) != str(sha):
                            raise ValueError(
                                "定位输入、手眼标定或原基元已变化，请重新定位并预览"
                            )
    cfg = json.loads(str(action["config"]))
    staged = STAGE_HOVER in action["stage"]
    if use_sleeves:
        if calibration is None:
            raise ValueError("启用指套监测时必须先完成指套标定")
        limit = np.asarray(limit, float)
        if limit.shape != (5,) or not np.isfinite(limit).all() or np.any(limit <= 0):
            raise ValueError("按 Gaia 拇食中无小配置五个有效的单点 ADC 增量停机阈值")
        if approval is not None and approval != (digest(path), digest(calibration), tuple(limit)):
            raise ValueError("计划、指套标定或停机阈值已更改，请重新预览")
        cal = dict(np.load(calibration))
        zero = cal["baseline"]
        if (
            not np.array_equal(cal["order"], ORDER)
            or zero.shape != (5, 9)
            or not np.isfinite(zero).all()
        ):
            raise ValueError("指套基线或映射无效")
        if np.any(limit <= cal["noise"]) or np.any(limit >= 65535 - zero[ORDER].max(1)):
            raise ValueError("停机阈值落在噪声或量程之外")
    elif approval is not None and approval != (digest(path), None, None):
        raise ValueError("位置计划已更改，请重新预览")
    if digest(hw.replay.MODEL) != str(action["model_sha"]):
        raise ValueError("模型已更改")
    model = hw.load_model()
    reader = Sleeves(str(cal["address"]) or None) if use_sleeves else None
    out = path.parent / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    np.savez(out / "plan.npz", **action)
    clock = []
    clock_phases = []
    active_phases = action["phase"]

    def make_monitor(phase_offset, phase_end):
        def _monitor(i, elapsed):
            if reader is not None:
                reader.check()
            clock.append(time.monotonic_ns())
            idx = min(phase_offset + i, phase_end)
            clock_phases.append(float(active_phases[idx]))

        return _monitor

    status = "interrupted"
    try:
        with ExitStack() as stack:
            if reader is not None:
                reader.connect(stack)
                reader.limit = limit
                reader.baseline = zero
                reader.collect(0.5)
            arm, hand = hw.devices(stack, cfg, read_only=False)
            if not arm.is_enabled() or tuple(hand.joint_names) != HAND_NAMES:
                raise ValueError("设备未就绪")
            hw.prepare_hand(hand, allow_enable=False)
            columns = hw.check_trajectory(
                action["time_s"],
                action["qpos"],
                model,
                HAND_NAMES,
                hand.get_joint_limits(),
            )
            arm_tol = hw.START_TOLERANCE if staged else 0.002
            hand_tol = 0.04 if staged else 0.01
            if staged and stages == "massage":
                close_idx = int(np.flatnonzero(action["stage"] == STAGE_CLOSE)[0])
                expected_arm = action["qpos"][close_idx, columns[0]]
                expected_hand = action["qpos"][close_idx, columns[1]]
            else:
                expected_arm = action["start"][:6]
                expected_hand = action["start"][6:]
            hw.check_start(hw.stationary_joint(arm), expected_arm, arm_tol, "RM65")
            hw.check_start(
                hand.get_joint_positions(), expected_hand, hand_tol, "GaiaHand"
            )
            if reader is not None:
                reader.check()
            if staged:
                stage = action["stage"]
                descend_idx = int(np.flatnonzero(stage == STAGE_DESCEND)[0])
                close_idx = int(np.flatnonzero(stage == STAGE_CLOSE)[0])
                massage_idx = int(np.flatnonzero(stage == STAGE_MASSAGE)[0])
                monitors = (
                    make_monitor(0, descend_idx),
                    make_monitor(descend_idx, close_idx),
                    make_monitor(close_idx, massage_idx),
                    make_monitor(massage_idx, len(stage) - 1),
                )
                _follow_staged_massage(
                    arm,
                    hand,
                    cfg,
                    action,
                    columns,
                    monitors,
                    stages=stages,
                    pause_at_hover=pause_at_hover,
                    confirm=confirm,
                    before_stage2=(reader.check if reader is not None else None),
                )
            else:
                hw.follow(
                    arm,
                    hand,
                    cfg,
                    action,
                    columns,
                    8089,
                    before_servo=make_monitor(0, len(active_phases) - 1),
                )
            if reader is not None:
                reader.check()
            status = "completed"
    except BaseException as exc:
        status = repr(exc)
        raise
    finally:
        if use_sleeves:
            save_log(
                out,
                reader.samples,
                np.array(clock, dtype=np.int64),
                clock_phases,
                zero,
                limit,
                status,
            )
        print("本轮记录", out, status)
    return out


def read_sleeves(out, seconds=3.0, address=None):
    """Record TG629-L independently. Never infer unloaded state from a snapshot."""
    if not 1 <= seconds <= 60:
        raise ValueError("采样时间应为 1–60 秒")
    reader = Sleeves(address)
    with ExitStack() as stack:
        reader.connect(stack)
        first = len(reader.samples)
        reader.collect(seconds)
        part = reader.samples[first:]
    stamps = np.array([t for t, _ in part], dtype=np.int64)
    raw = np.stack([a for _, a in part])
    gaia = raw[:, ORDER]
    folder = Path(out) / datetime.now().strftime("adc_only_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    path = folder / "adc.npz"
    np.savez_compressed(
        path,
        received_ns=stamps,
        raw_adc=raw,
        gaia_adc=gaia,
        order=ORDER,
        address=address or "",
        device="TG629-L",
    )
    print(
        "采样帧数", len(stamps), "最大包间隔 ms", round(np.diff(stamps).max() / 1e6, 2)
    )
    print("Gaia 拇食中无小，每行 9 路 ADC 中位数")
    print(np.median(gaia, axis=0))
    print(path)
    return path


class _UnreachablePose(ValueError):
    """A different approach orientation may have a continuous inverse solution."""

    def __init__(self, message, *, stage, active_mask=()):
        super().__init__(message)
        self.stage = stage
        # Only report bounds marked active by the solver. A large joint step
        # alone says nothing about whether that joint reached a limit.
        self.bounds = tuple(
            f"J{axis} {'上' if sign > 0 else '下'}限"
            for axis, sign in enumerate(active_mask, 1) if sign
        )


def _solve_thumb_cycle(robot, nominal_arm, rotation, shift):
    """Follow the rigidly transformed cycle on one continuous RM65 IK branch."""
    limits = robot.joint_limits

    def check_step(previous, current, label, stage):
        delta = np.abs(current - previous)
        axis = int(np.argmax(delta))
        if delta[axis] > .2:
            raise _UnreachablePose(
                f"拇指定位{label} J{axis+1} 变化 {delta[axis]:.5f} rad，超过 0.2 rad",
                stage=stage)

    def solve(position, orientation, seed, label, stage):
        def error(joints):
            pose = robot.forward(joints)
            return np.r_[pose[:3, 3] - position,
                         .2 * Rotation.from_matrix(pose[:3, :3] @ orientation.T).as_rotvec()]

        sol = least_squares(error, seed, bounds=limits.T, gtol=1e-11)
        residual = np.linalg.norm(sol.fun)
        if (not sol.success or not np.isfinite(sol.x).all()
                or not np.isfinite(residual) or residual > 1e-6):
            raise _UnreachablePose(
                f"拇指定位{label}逆解未收敛，位姿残差 {residual:.3g}",
                stage=stage, active_mask=sol.active_mask)
        check_step(seed, sol.x, label, stage)
        return sol.x

    # Continue from the original first pose to the lifted one. Intermediate
    # poses seed the solver only and are never added to the robot trajectory.
    previous = nominal_arm[0]
    first = robot.forward(previous)
    first_goal = rotation @ first[:3, 3] + shift
    rotvec = Rotation.from_matrix(rotation).as_rotvec()
    for u in (.25, .5, .75):
        previous = solve((1.-u)*first[:3, 3] + u*first_goal,
                         Rotation.from_rotvec(u*rotvec).as_matrix() @ first[:3, :3],
                         previous, f"首帧初始化 {u:.0%} ", "首帧")

    arm = np.empty_like(nominal_arm, dtype=float)
    for index, row in enumerate(nominal_arm):
        nominal = robot.forward(row)
        label = f"第 {index-1} → {index} 帧" if index else "第 0 帧"
        previous = solve(rotation @ nominal[:3, 3] + shift,
                         rotation @ nominal[:3, :3], previous, label, "周期" if index else "首帧")
        arm[index] = previous
    check_step(arm[-1], arm[0], f"周期衔接第 {len(arm)-1} → 0 帧", "周期")
    return arm


def _hover_and_descent(robot, limits, q_prim0, offset,
                        steps=20, approach_normal=None, hover_outward_vec=None, precontact_m=0.):
    """Solve backwards from the planned descent endpoint to a lateral hover."""
    tf0 = robot.forward(q_prim0)

    def solve_ik(goal, guess):
        def residual(a):
            tf = robot.forward(a)
            return np.r_[
                tf[:3, 3] - goal[:3, 3],
                0.2 * Rotation.from_matrix(tf[:3, :3] @ goal[:3, :3].T).as_rotvec(),
            ]

        sol = least_squares(
            residual, np.clip(guess, *limits.T), bounds=limits.T, max_nfev=120, gtol=1e-11
        )
        if np.linalg.norm(sol.fun) >= 1e-6 or np.max(np.abs(sol.x - guess)) > 0.2:
            raise _UnreachablePose(
                f"斜上方悬停位（基座上抬 {offset[2] * 1000:.1f} mm，水平位移 {np.linalg.norm(offset[:2]) * 1000:.0f} mm）"
                "超出 RM65 连续可达范围，请检查悬停高度、后退及外移距离。",
                stage="悬停接近", active_mask=sol.active_mask)
        return sol.x

    upward = [np.asarray(q_prim0, float)]
    for s in np.linspace(0.0, 1.0, steps + 1)[1:]:
        goal = tf0.copy()
        shift = s * offset
        if approach_normal is not None:
            # The last waypoint lies 25 mm outside the original contact target.
            via = (.025 - precontact_m) * approach_normal
            shift = (2*s * via if s <= .5 else via + (2*s - 1)*(offset - via))
        if hover_outward_vec is not None:
            # Blend back before the final normal approach. Both ends have
            # zero lateral slope, including the join at the 25 mm waypoint.
            u = max(0., 2*s - 1.) if approach_normal is not None else s
            shift = shift + u*u*(3. - 2.*u) * hover_outward_vec
        goal[:3, 3] = tf0[:3, 3] + shift
        upward.append(solve_ik(goal, upward[-1]))
    return upward[-1].copy(), np.asarray(upward[::-1], float)


def position_plan(
    source,
    folder,
    config,
    repeats=1,
    slowdown=2.0,
    *,
    start_arm=None,
    start_hand=None,
    read_live=False,
    hover_height_m=0.10,
    hover_force_height_m=None,
    hover_force_back_m=None,
    hover_offset_shoulder_m=None,
    hover_back_m=0.0,
    hover_outward_m=0.0,
    hover_hold_s=1.0,
    prep_slowdown=3.0,
    descend_speed_scale=1.0,
    thumb_frame=None,
    thumb_lift_deg=5.,
    thumb_lift_range=None,
    wrist_yaw_range=None,
    finger_clearance_mm=None,
    cloud_inflation_mm=None,
    height_offsets_mm=(0., 12.),
    rejected_poses=(),
):
    """Build 4-stage plan: hover above (open) -> descend to start -> close hand -> repeat massage."""
    from scripts.rm65_gaia_skeleton_solver import ArmHandKinematics
    from modules.offline_grasp.tactile_surface import palmar_pad_points
    from modules.sim_teleop.scene import FINGERS as names

    # Shoulder XYZ replaces the three legacy approach distances, not the force reference.
    if hover_offset_shoulder_m is not None:
        hover_offset_shoulder_m = np.asarray(hover_offset_shoulder_m, float)
        if hover_offset_shoulder_m.shape != (3,) or not np.isfinite(hover_offset_shoulder_m).all():
            raise ValueError("肩部系悬停偏置须为有限的三维向量")
        hover_outward_m, y_m, hover_height_m = hover_offset_shoulder_m
        hover_back_m = -y_m
    if hover_force_back_m is None:
        hover_force_back_m = hover_back_m
    if not 0. <= hover_force_back_m <= .15:
        raise ValueError("施力方向的参考后退距离须在 0–150 mm 之间")
    if hover_force_height_m is None:
        hover_force_height_m = hover_height_m
    if not 0.02 <= hover_force_height_m <= 0.30:
        raise ValueError("施力方向的参考高度须在 20–300 mm 之间")
    if (isinstance(descend_speed_scale, bool)
            or not isinstance(descend_speed_scale, (int, float, np.integer, np.floating))
            or not .1 <= descend_speed_scale <= 1.):
        raise ValueError("下降速度比例须在 0.1 到 1.0 之间")
    if (
        type(repeats) is not int
        or not 1 <= repeats <= 30
        or not 1 <= slowdown <= 10
        or not 1 <= prep_slowdown <= 10
        or not 0.02 <= hover_height_m <= 0.30
        or not 0.0 <= hover_back_m <= 0.15
        or not 0.2 <= hover_hold_s <= 5.0
    ):
        raise ValueError("参数范围无效：周期 1–30、倍速 1–10、悬停高度 20–300 mm、后退 0–150 mm、停顿 0.2–5 s")
    if cloud_inflation_mm is not None:
        if thumb_frame is None or not 0. < cloud_inflation_mm < 25.:
            raise ValueError("点云膨胀层需要拇指目标和 0 到 25 mm 之间的间距")
        if finger_clearance_mm is not None and finger_clearance_mm < cloud_inflation_mm:
            raise ValueError("四指间隙不能小于点云膨胀层")
    poses = None
    if any(x is not None for x in (thumb_lift_range, wrist_yaw_range, finger_clearance_mm)):
        import massage_thumb
        if (thumb_frame is None or finger_clearance_mm is None
                or not np.isfinite(finger_clearance_mm) or finger_clearance_mm <= 0.
                or not len(height_offsets_mm) or not np.isfinite(height_offsets_mm).all()):
            raise ValueError("姿态搜索需要拇指点云、正的四指间隙和有效的复核高度")
        poses = massage_thumb.pose_grid(thumb_lift_range, wrist_yaw_range)

    sha = digest(source)
    with np.load(source) as motion:
        palmar = bool(motion.get("palmar", False))
        q = motion["q_rad"]
        period = float(motion["period"])
        phase = motion["phase"]
        obs_q = motion["observation_q"] if "observation_q" in motion else q[0, :6]
        shoulders_base_m = motion["shoulders_base_m"] if "shoulders_base_m" in motion else None
        T_base_shoulder = motion["T_base_shoulder"] if "T_base_shoulder" in motion else None
    if hover_offset_shoulder_m is not None:
        if T_base_shoulder is None:
            raise ValueError("悬停 XYZ 偏置需要肩部坐标系 T_base_shoulder")
        R_shoulder = check_SE3(T_base_shoulder)[:3, :3]
    if (
        q.ndim != 2
        or q.shape[1] != 22
        or len(q) < 6
        or not np.isfinite(q).all()
        or not np.isfinite(period)
        or period <= 0
        or phase.shape != (len(q),)
        or not np.allclose(phase, np.arange(len(q)) / len(q))
        or sha != digest(source)
    ):
        raise ValueError("运动基元的关节、时间或相位无效")
    model = hw.load_model()
    kin = ArmHandKinematics(
        model,
        dict(
            control_names=HAND_NAMES,
            tip_offsets_m=dict(zip(names, palmar_pad_points(model))),
        ),
    )
    arm, hand = kin.addresses[:6], kin.addresses[6:]
    robot = RM65Kinematics("RM65-B")

    if read_live:
        with ExitStack() as stack:
            arm_dev, hand_dev = hw.devices(stack, config, read_only=True)
            if tuple(hand_dev.joint_names) != HAND_NAMES:
                raise ValueError("GaiaHand 关节顺序不匹配")
            hw.prepare_hand(hand_dev, allow_enable=False)
            hand_limits = np.asarray(hand_dev.get_joint_limits())
            arm_start = np.asarray(hw.stationary_joint(arm_dev), float)
            hand_start = hw.normalize_hand_start(
                model, HAND_NAMES, hand_dev.get_joint_positions(), hand_limits,
                tolerance=np.deg2rad(1.0),
            )
    else:
        hand_limits = model.jnt_range[kin.joint_ids[6:]].copy()
        arm_start = np.asarray(obs_q if start_arm is None else start_arm, float)
        hand_start = (
            np.clip(np.zeros(16), hand_limits[:, 0], hand_limits[:, 1])
            if start_hand is None
            else np.asarray(start_hand, float)
        )
    hw.check_limits(arm_start[None], robot.joint_limits, "RM65 起点", joint_names=hw.ARM_NAMES)
    hw.check_limits(hand_start[None], hand_limits, "GaiaHand 起点", joint_names=HAND_NAMES)

    if not np.isfinite(hover_outward_m) or hover_outward_m < 0:
        raise ValueError("悬停外移距离必须是非负有限值")
    back = np.zeros(3, float)
    outward = np.zeros(3, float)
    if hover_force_back_m > 0. or (hover_offset_shoulder_m is None and (hover_back_m > 0. or hover_outward_m > 0.)):
        if shoulders_base_m is not None:
            x_sh = np.asarray(shoulders_base_m[1], float) - np.asarray(shoulders_base_m[0], float)
            back = np.cross(x_sh, [0., 0., 1.])
        elif T_base_shoulder is not None:
            x_sh = np.asarray(T_base_shoulder[:3, 0], float)
            back = -np.asarray(T_base_shoulder[:3, 1], float).copy()
            back[2] = 0.
        else:
            raise ValueError("悬停后退或外移需要定位文件中的双肩坐标或肩部坐标系")
        # Shoulder 0 is the reference, shoulder 1 the target. Project onto
        # the horizontal plane so different shoulder heights do not change Z.
        outward = np.array([x_sh[0], x_sh[1], 0.])
        for direction in (outward, back):
            if not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-6:
                raise ValueError("无法从双肩确定水平外移或后退方向")
        back /= np.linalg.norm(back)
        outward /= np.linalg.norm(outward)
    force_offset = np.array([0., 0., hover_force_height_m]) + hover_force_back_m * back
    if hover_offset_shoulder_m is None:
        hover_offset = np.array([0., 0., hover_height_m]) + hover_back_m * back
        hover_outward_vec = hover_outward_m * outward
    else:
        # Rotate displacements only. Blend shoulder X out before the final normal approach.
        hover_offset = R_shoulder[:, 1:] @ hover_offset_shoulder_m[1:]
        hover_outward_vec = R_shoulder[:, 0] * hover_outward_m

    preshape = hand_start.copy()
    candidates = [{}]
    rejected_links = Counter()
    if thumb_frame is not None:
        import massage_thumb
        hw.check_error(hand_start[4:], np.zeros(12), hw.HAND_ZERO_TOLERANCE,
                       "请先张开其余四指，再规划拇指先接触")
        preshape[:4] = q[0, 6:10]
        if poses is None:
            candidates = [massage_thumb.target(thumb_frame, kin, q[0], hand_start, thumb_lift_deg)]
        else:
            candidates = massage_thumb.screened_targets(
                thumb_frame, kin, q[0], hand_start,
                (pose for pose in poses if pose not in rejected_poses),
                height_offsets_mm, finger_clearance_mm, cloud_inflation_mm)

        if cloud_inflation_mm is not None:
            candidates = massage_thumb.inflated_candidates(
                candidates, thumb_frame, kin, np.r_[q[0,:6], preshape],
                height_offsets_mm, cloud_inflation_mm, hover=hover_offset,
                outward=hover_outward_vec, rejected_links=rejected_links)

    failures = Counter()
    bounds = defaultdict(Counter)
    for thumb_plan in candidates:
        try:
            # Transform the complete cycle, never just the first frame.
            arm_cycle = (_solve_thumb_cycle(robot, q[:, :6], thumb_plan["thumb_rotation_base"],
                                             thumb_plan["thumb_shift_m"]) if thumb_plan else q[:, :6])
            # The nominal cycle starts outside the shoulder. Only force control
            # travels the remaining gap. Keep hover fixed relative to the anatomy.
            gap = thumb_plan.get("precontact_m", 0.)
            delta = gap * thumb_plan["thumb_normal_base"] if gap else 0.
            q_hover, descent_arm = _hover_and_descent(
                robot, robot.joint_limits, arm_cycle[0], hover_offset - delta,
                approach_normal=thumb_plan.get("thumb_normal_base"), hover_outward_vec=hover_outward_vec,
                precontact_m=gap)
        except _UnreachablePose as exc:
            if poses is None:
                raise
            failures[exc.stage] += 1
            bounds[exc.stage].update(exc.bounds)
            continue
        if thumb_plan:
            q = q.copy()
            q[:, :6] = arm_cycle
        if poses is not None:
            thumb_plan.update(finger_clearance_mm=float(finger_clearance_mm))
        break
    else:
        # Exhaustion partitions the grid: previously simulated poses were
        # skipped and every pose yielded by the screen failed continuous IK.
        if poses is None:
            raise massage_thumb.EarlyFingerContact("25 mm 内没有满足点云膨胀层的预接触位")
        simulated = sum(pose in rejected_poses for pose in poses)
        unreachable = sum(failures.values())
        guard_blocked = sum(rejected_links.values())
        clearance_out = len(poses) - simulated - unreachable - guard_blocked
        details = []
        for stage, count in failures.items():
            limits = "、".join(f"{name} {n} 组" for name, n in sorted(bounds[stage].items()))
            details.append(f"{stage} {count} 组" + (f"（{limits}）" if limits else ""))
        stages = "，其中" + "、".join(details) if details else ""
        guard_note = ""
        if rejected_links:
            link, count = rejected_links.most_common(1)[0]
            guard_note = f"最常见撞入部件为 {link}（{count} 组）"

        screen_name = "四指间隙预筛" if cloud_inflation_mm is None else "四指间隙与点云膨胀层预筛"
        if simulated:
            reason = "MuJoCo 完整仿真全部未通过。"
        elif unreachable:
            reason = "未进入完整仿真。请检查关节限位、逆解连续性和悬停位置。"
        elif guard_blocked:
            reason = f"未进入完整仿真。{guard_note}，请调整视角补采深度。"
        else:
            reason = f"未进入完整仿真。请检查四指间隙（至少 {finger_clearance_mm:g} mm）和预接触位。"
        raise massage_thumb.EarlyFingerContact(
            f"共 {len(poses)} 组姿态，{screen_name}淘汰 {clearance_out} 组，保护区拦截 {guard_blocked} 组，"
            f"逆解不可达 {unreachable} 组{stages}，完整仿真淘汰 {simulated} 组。{reason}"
        )

    def pack(arm_rows, hand_rows):
        rows = np.tile(model.qpos0, (len(arm_rows), 1))
        rows[:, arm] = arm_rows
        rows[:, hand] = hand_rows
        rows[:, kin.followers] = rows[:, kin.drivers]
        return rows

    # 过程 1：先转基座 joint1 对准目标肩侧，再伸向斜上方悬停位，避免张开的手指横扫过假人头部/人脸
    approach = [arm_start, q_hover]
    if abs(float(q_hover[0] - arm_start[0])) > 0.1:
        waypoint = arm_start.copy()
        waypoint[0] = q_hover[0]
        approach.insert(1, waypoint)
    _, qp1, _ = hw.retime(
        np.linspace(0.0, 1.0, len(approach)),
        pack(approach, [hand_start] * len(approach)),
        arm,
        hand,
        prep_slowdown,
        settle=hover_hold_s,
        fixed_hold=True,
        preparation=True,
    )
    if thumb_plan:
        thumb_plan["thumb_preshape_start"] = len(qp1)-1
        _, pre, _ = hw.retime(
            np.array([0., 1.]), pack([q_hover, q_hover], [hand_start, preshape]),
            arm, hand, prep_slowdown, settle=hover_hold_s, fixed_hold=True, preparation=True)
        qp1 = np.concatenate((qp1[:-1], pre))
    # 过程 2：保持预成型的手指关节，沿规划的接近路径下降。
    descent_knots = np.linspace(0.0, 1.0, len(descent_arm))
    descent_rows = pack(descent_arm, np.tile(preshape, (len(descent_arm), 1)))
    t2, qp2, motion_s = hw.retime(
        descent_knots, descent_rows, arm, hand, prep_slowdown, settle=0.4, preparation=True,
    )
    if descend_speed_scale < 1.:
        # The knots span one second, so the rate-limited scale is the motion
        # duration. Stretch only that part and keep the original end hold.
        t2, qp2, motion_s = hw.retime(
            descent_knots, descent_rows, arm, hand, motion_s / descend_speed_scale,
            settle=t2[-1] - motion_s, fixed_hold=True, preparation=True,
        )
    # 过程 3：机械臂静止，手从张开合拢到基元初始手型
    _, qp3, _ = hw.retime(
        np.array([0.0, 1.0]),
        pack([q[0, :6], q[0, :6]], [preshape, q[0, 6:]]),
        arm,
        hand,
        prep_slowdown,
        settle=0.4,
        preparation=True,
    )
    # 过程 4：臂手同步重复执行按摩基元
    seq = np.arange(repeats * len(q) + 1)
    knots = seq * period / len(q)
    rows4 = pack(q[seq % len(q), :6], q[seq % len(q), 6:])
    _, _, scale = hw.retime(knots, rows4, arm, hand, slowdown)
    hand_dt = hw.ARM_PERIOD * hw.HAND_STRIDE
    scale = np.ceil(scale * period / hand_dt) * hand_dt / period
    t4, qp4, scale = hw.retime(knots, rows4, arm, hand, scale)

    qp = np.concatenate((qp1[:-1], qp2[:-1], qp3[:-1], qp4))
    t = np.arange(len(qp)) * hw.ARM_PERIOD
    hw.check_trajectory(t, qp, model, HAND_NAMES, hand_limits)

    n1, n2, n3, n4 = len(qp1) - 1, len(qp2) - 1, len(qp3) - 1, len(qp4)
    stage = np.concatenate(
        [
            np.full(n1, STAGE_HOVER),
            np.full(n2, STAGE_DESCEND),
            np.full(n3, STAGE_CLOSE),
            np.full(n4, STAGE_MASSAGE),
        ]
    )
    cycle_s = period * scale
    ph4 = np.minimum(t4 / cycle_s, repeats) % 1.0
    ph4[np.isclose(ph4, 1, atol=1e-10, rtol=0)] = 0
    ph = np.r_[np.zeros(n1 + n2 + n3), ph4]

    preview = np.stack(
        [kin.evaluate(row[kin.addresses])["tips"] for row in qp[:: hw.HAND_STRIDE]]
    )
    folder = Path(folder) / datetime.now().strftime("position_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    path = folder / "plan.npz"
    extra = {
        "palmar": palmar,
        "hover_back_m": float(hover_back_m),
        "hover_outward_m": float(hover_outward_m),
        "hover_outward_base_m": hover_outward_vec,
        "hover_offset_base_m": hover_offset + hover_outward_vec,
        "hover_force_offset_base_m": force_offset,
    }
    if hover_offset_shoulder_m is not None:
        extra["hover_offset_shoulder_m"] = hover_offset_shoulder_m
    if shoulders_base_m is not None:
        extra["shoulders_base_m"] = np.asarray(shoulders_base_m, float)
    if T_base_shoulder is not None:
        extra["T_base_shoulder"] = np.asarray(T_base_shoulder, float)
    np.savez(
        path,
        time_s=t,
        qpos=qp,
        phase=ph,
        period=cycle_s,
        start=np.r_[arm_start, hand_start],
        q_hover=q_hover,
        hover_height_m=float(hover_height_m),
        hover_hold_s=float(hover_hold_s),
        descend_speed_scale=float(descend_speed_scale),
        descend_motion_s=float(motion_s),
        descend_duration_s=float(t2[-1]),
        live_start=bool(read_live),
        primitive_start=q[0],
        stage_frames=np.array([0, n1, n1 + n2, n1 + n2 + n3, len(qp) - 1]),
        tip_preview=preview,
        stage=stage,
        config=json.dumps(config),
        repeats=repeats,
        model_sha=digest(hw.replay.MODEL),
        source_sha=sha,
        source_path=str(Path(source).resolve()),
        active_indices=kin.addresses,
        **thumb_plan,
        **extra,
    )
    return path


def _draw_shoulder_skeleton(scene, shoulders_base_m, T_base_shoulder=None):
    """Draw the massaged subject as a shoulder bone line (2 endpoints + bar + frame axes)."""
    import mujoco

    if shoulders_base_m is not None:
        pair = np.asarray(shoulders_base_m, dtype=float)
        if pair.shape == (2, 3) and np.isfinite(pair).all():
            # Shoulder bone segment connecting reference shoulder -> target shoulder
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3),
                pair[0],
                np.eye(3).ravel(),
                np.array([1.0, 0.55, 0.12, 1.0], dtype=np.float32),
            )
            mujoco.mjv_connector(
                geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.006, pair[0], pair[1]
            )
            scene.ngeom += 1

            # Two shoulder landmark spheres (yellow: reference, cyan-green: target)
            for point, radius, color in (
                (pair[0], 0.014, [1.0, 0.80, 0.25, 1.0]),
                (pair[1], 0.015, [0.0, 0.92, 0.76, 1.0]),
            ):
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(
                    geom,
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, radius),
                    point,
                    np.eye(3).ravel(),
                    np.array(color, dtype=np.float32),
                )
                scene.ngeom += 1

    if T_base_shoulder is not None:
        pose = np.asarray(T_base_shoulder, dtype=float)
        if pose.shape == (4, 4) and np.isfinite(pose).all():
            origin = pose[:3, 3]
            rot = pose[:3, :3]
            for axis, color in enumerate(
                ([0.9, 0.15, 0.15, 1.0], [0.15, 0.8, 0.25, 1.0], [0.15, 0.45, 0.95, 1.0])
            ):
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(
                    geom,
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                    np.zeros(3),
                    origin,
                    np.eye(3).ravel(),
                    np.array(color, dtype=np.float32),
                )
                mujoco.mjv_connector(
                    geom,
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                    0.0025,
                    origin,
                    origin + rot[:, axis] * 0.055,
                )
                scene.ngeom += 1


def preview_mujoco(plan_path, *, speed=1.0, prep_speed=None):
    """Interactive MuJoCo preview of the planned massage trajectory with shoulder bone line."""
    import mujoco
    import mujoco.viewer as viewer

    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("speed 必须是有限正数")
    prep_speed = speed if prep_speed is None else prep_speed
    if not np.isfinite(prep_speed) or prep_speed <= 0:
        raise ValueError("prep_speed 必须是有限正数")

    plan_path = Path(plan_path)
    with np.load(plan_path) as data:
        t = np.asarray(data["time_s"], float)
        qpos = np.asarray(data["qpos"], float)
        stage = data["stage"] if "stage" in data else np.full(len(t), STAGE_MASSAGE)
        shoulders = data["shoulders_base_m"] if "shoulders_base_m" in data else None
        T_shoulder = data["T_base_shoulder"] if "T_base_shoulder" in data else None
        source_path = str(data["source_path"]) if "source_path" in data else None

    if (shoulders is None or T_shoulder is None) and source_path and Path(source_path).is_file():
        with np.load(source_path) as src:
            if shoulders is None and "shoulders_base_m" in src:
                shoulders = np.asarray(src["shoulders_base_m"], float)
            if T_shoulder is None and "T_base_shoulder" in src:
                T_shoulder = np.asarray(src["T_base_shoulder"], float)

    preview_t = t / speed
    massage_idx = np.flatnonzero(stage == STAGE_MASSAGE)
    if prep_speed != speed and massage_idx.size and massage_idx[0] > 0:
        split = int(massage_idx[0])
        preview_t[:split] = t[:split] / prep_speed
        preview_t[split:] = t[split] / prep_speed + (t[split:] - t[split]) / speed

    model = hw.load_model()
    model.vis.headlight.ambient[:] = [0.48] * 3
    model.vis.headlight.diffuse[:] = [0.72] * 3
    mj_data = mujoco.MjData(model)

    lookat = (
        shoulders.mean(axis=0) * 0.65 + np.array([0.0, 0.0, 0.12])
        if shoulders is not None
        else np.array([-0.15, -0.20, 0.25])
    )
    print(
        f"打开 MuJoCo 预览：准备段 {prep_speed:g}×，按摩段 {speed:g}×，单轮播放 {preview_t[-1]:.1f} s（关闭窗口返回）。",
        flush=True,
    )
    print("肩部骨骼点线：黄点=参照肩，青绿点=目标肩，橙线=双肩连线，RGB轴=目标肩坐标系。", flush=True)

    last_stage = None
    with viewer.launch_passive(model, mj_data) as window:
        window.cam.lookat[:] = lookat
        window.cam.distance = 1.25
        window.cam.azimuth = 125.0
        window.cam.elevation = -18.0
        window.opt.geomgroup[0] = 0
        start = time.monotonic()
        total = float(preview_t[-1])
        while window.is_running():
            elapsed = (time.monotonic() - start) % total if total > 0 else 0.0
            idx = min(int(np.searchsorted(preview_t, elapsed, side="right")) - 1, len(t) - 1)
            idx = max(idx, 0)
            cur_stage = str(stage[idx])
            if cur_stage != last_stage:
                print(f"  [MuJoCo 预览] 阶段：{cur_stage} (计划时间 {t[idx]:.2f} s)", flush=True)
                last_stage = cur_stage
            with window.lock():
                mj_data.qpos[:] = qpos[idx]
                mujoco.mj_forward(model, mj_data)
                window.user_scn.ngeom = 0
                _draw_shoulder_skeleton(window.user_scn, shoulders, T_shoulder)
            window.sync()
            time.sleep(0.015)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Massage bench utilities")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_prev = sub.add_parser("preview-mujoco", help="在 MuJoCo 中预览按摩计划与肩部骨骼点线")
    p_prev.add_argument("plan", type=Path)
    p_prev.add_argument("--speed", type=float, default=1.0)
    p_prev.add_argument("--prep-speed", type=float, default=None)
    args = parser.parse_args()
    if args.cmd == "preview-mujoco":
        preview_mujoco(args.plan, speed=args.speed, prep_speed=args.prep_speed)
