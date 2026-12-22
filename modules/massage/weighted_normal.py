"""Per-finger shoulder normals. Internal order is thumb, index, middle, ring, little."""
import csv
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .localize import build_task_frame, estimate_shoulder_normal


def _weights(values):
    v = np.asarray(values, float)
    if v.ndim == 1:
        v = v[None, :]
    if (v.ndim != 2 or v.shape[1] != 5 or not len(v) or not np.isfinite(v).all()
            or np.any(v < 0) or v.max() <= 0):
        raise ValueError("需要五指有效的非负按压力，且合计大于零")
    avg = (v / v.max()).mean(axis=0)
    return avg / avg.sum()


def _glove_load(video, cycle_path):
    # Camera A's SDK system clock is the epoch used to extract MediaPipe cycles.
    with np.load(cycle_path, allow_pickle=False) as cycle:
        if str(cycle["session"]) != video.name:
            raise ValueError("手套和示教周期不属于同一次录制")
        start, end = cycle["bounds_s"][[0, -1]]
    with (video / "camera_A.csv").open() as stream:
        origin_ns = int(next(csv.DictReader(stream))["sdk_system_us"]) * 1000
    times, adc = [], []
    with (video / "glove_raw.jsonl").open() as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            values = rec["data"]["adc"]
            if len(values) == 45:
                times.append((int(rec["received_unix_ns"]) - origin_ns) * 1e-9)
                adc.append(values)
    t = np.asarray(times)
    rest = (t >= 0) & (t < min(2., start))
    use = (t >= start) & (t <= end)
    if (rest.sum() < 5 or use.sum() < 5 or np.any(np.diff(t) < 0)
            or np.diff(np.r_[start, t[use], end]).max() > .12):
        raise ValueError("右手示教基线或按揉段缺帧")
    a = np.asarray(adc, float).reshape(-1, 5, 9)
    # TG181-R finger order follows capture/glove/live_view.py. Preserve relative
    # amplitudes across digits instead of scaling each by its own maximum.
    delta = np.maximum(0., a[use] - np.median(a[rest], axis=0))
    load = np.sort(delta, axis=-1)[..., -2:].mean(axis=-1)
    load[load < 100.] = 0.  # ADC noise gate, as in extract_tactile_activation
    return load


def demo_weights(video, cycle_path, use_demo, fixed_little_first):
    """Return one normalized weight vector for the whole selected demonstration."""
    video = Path(video)
    fixed = _weights(fixed_little_first[::-1])
    if not use_demo:
        return fixed, "固定比例（示教压力开关关闭）"
    pressure = video / "demo_pressure.npz"
    try:
        if pressure.is_file():
            with np.load(pressure, allow_pickle=False) as data:
                if "session" in data and str(data["session"]) != video.name:
                    raise ValueError("压力文件与示教会话不符")
                return _weights(data["finger_force_n"]), "示教五指平均按压力 (N)"
        if (video / "glove_raw.jsonl").is_file():
            return _weights(_glove_load(video, cycle_path)), "示教右手相对压力 (ADC)"
    except (ValueError, KeyError, TypeError, OSError, EOFError, BadZipFile, StopIteration, OverflowError) as exc:
        return fixed, f"固定比例（示教压力无效，{exc}）"
    return fixed, "固定比例（本次示教无五指压力）"


def apply_weights(frame, weights, radius_m):
    """Use the normalized weighted direction directly, keeping the physical fixture unchanged."""
    if not frame["used_cloud"]:
        return frame
    hand = frame["hand_base_m"]
    if hand is None or hand.ndim != 3 or hand.shape[1] < 21:
        raise ValueError("加权法向需要五指轨迹")
    tips = hand[:, [4, 8, 12, 16, 20]].mean(axis=0)
    if not np.isfinite(tips).all():
        raise ValueError("指尖轨迹无效")
    w = _weights(weights)
    T = frame["T_base_shoulder"]
    normals, points = np.zeros((5, 3)), np.zeros((5, 3))
    for i in np.flatnonzero(w > 0):
        # Side patches may be steeper than the combined control axis.
        normal, patch = estimate_shoulder_normal(
            frame["cloud_base"], tips[i], T, ref_point_base=frame["wrist_center_base"],
            radius_m=radius_m, max_tilt_deg=90.)
        point = patch["surface_point_base"]
        if not patch["used_cloud"] or np.linalg.norm(point - tips[i]) > radius_m:
            digit = ("拇指", "食指", "中指", "无名指", "小指")[i]
            reason = patch["reason"] if not patch["used_cloud"] else "指尖距点云过远"
            return dict(frame, used_cloud=False, reason=f"{digit}局部法向不可用（{reason}）")
        normals[i], points[i] = normal, point
    avg = w @ normals
    length = np.linalg.norm(avg)
    if length < 1e-6:
        return dict(frame, used_cloud=False, reason="五指法向相互抵消")
    control = avg / length
    tilt = np.degrees(np.arccos(np.clip(control @ T[:3, 2], -1., 1.)))
    sh = frame["shoulders_base_m"]
    return dict(frame, R_base_surface=frame["R_base_task"], normal_base=control,
                R_base_task=build_task_frame(control, sh[1] - sh[0]),
                finger_weights=w, finger_normals_base=normals, finger_points_base=points,
                raw_normal_base=control.copy(), raw_tilt_deg=tilt, tilt_deg=tilt,
                reason="五指局部法向加权")
