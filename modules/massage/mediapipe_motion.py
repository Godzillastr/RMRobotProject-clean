"""Shoulder-relative, weak-perspective hand motion from two complementary RGB views.

No camera-to-camera geometry is assumed. Only changes in projected shoulder X/Z
are observed. The reference contributes a single hand pose and a scale.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def paired_frames(ta, tb, tolerance_us=18_000):
    """Mutual nearest SDK timestamps. Keep only unambiguous one-to-one pairs."""

    def nearest(clock, query):
        if not len(clock) or np.any(np.diff(clock) <= 0):
            raise ValueError("SDK 时间戳为空或不严格递增")
        right = np.minimum(np.searchsorted(clock, query), len(clock) - 1)
        left = np.maximum(right - 1, 0)
        return np.where(
            abs(clock[left] - query) <= abs(clock[right] - query), left, right
        )

    a = nearest(ta, tb)
    b = nearest(tb, ta)
    ib = np.flatnonzero(
        (b[a] == np.arange(len(tb))) & (abs(ta[a] - tb) <= tolerance_us)
    )
    if not len(ib):
        raise ValueError("双相机时间轴没有可用配对")
    return a[ib], ib


def cycle(tracks, samples=48):
    """Aggregate all usable cycles on the same thumb phase, without filling missing detections."""
    times = tracks["time_s"]
    peaks = tracks["thumb_peaks_pair_index"]
    if len(peaks) < 4 or np.any(np.diff(peaks) <= 0) or np.any(np.diff(times) <= 0):
        raise ValueError("有效按揉周期不足或时间顺序异常")
    bounds = times[peaks]
    phase = np.arange(samples) / samples
    grid = bounds[:-1, None] + np.diff(bounds)[:, None] * phase
    out = dict(
        phase=phase,
        period_s=np.median(np.diff(bounds)),
        bounds_s=bounds,
        period_per_cycle_s=np.diff(bounds),
        grid_s=grid,
        session=tracks["session"],
    )
    combined = np.empty((samples, 21, 2))
    for cam, ids in (("A", np.arange(5)), ("B", np.arange(5, 21))):
        # Both views use u along anatomical left->right and v down in the image.
        # Interpolate each on its own clock. Do not bridge dropped frames.
        t = times if cam == "A" else times + tracks["B_minus_A_ms"] * 1e-3
        if np.any(np.diff(t) <= 0):
            raise ValueError("相机时间轴异常")
        right = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
        gap = (t[right] - t[right - 1] > 0.12) | (grid < t[0]) | (grid > t[-1])
        out[cam + "_landmarks"] = ids
        for field in ("right_shoulder_uv", "right_shoulder_delta_px"):
            values = tracks[cam + "_" + field][:, ids].reshape(len(t), -1)
            rows = np.stack([np.interp(grid, t, col) for col in values.T], axis=-1)
            rows[gap] = np.nan
            valid = np.isfinite(rows).all(-1).sum(0)
            if valid.min() < 3:
                raise ValueError(
                    f"{cam} 视角某些相位不足 3 个有效周期，请检查遮挡与分段"
                )
            med = np.nanmedian(rows, axis=0).reshape(samples, len(ids), 2)
            out[cam + "_" + field] = med
            if field.endswith("_uv"):
                combined[:, ids] = med
                out[cam + "_n_valid"] = valid
            else:
                data = rows.reshape(len(bounds) - 1, samples, len(ids), 2)
                out[cam + "_cycles_px"] = data
                out[cam + "_mad_px"] = np.nanmedian(abs(data - med), axis=0)
    out["shoulder_uv"] = combined
    return out


def _fit_finger(base, segments, targets):
    """Fit three rotations, not free joint translations, so bone lengths stay fixed."""
    # Position residuals in mm. Constrain unobserved depth and axial twist.
    weights = np.array([1.0, 2.0, 1.0])[:, None] * np.array([1.0, 0.6, 1.0])
    weights[-1] *= 3.0

    def fk(q):
        rot = Rotation.from_rotvec(q.reshape(3, 3))
        return base + np.cumsum(rot.apply(segments), axis=0)

    def residual(q):
        return np.r_[((fk(q) - targets) * weights * 1000).ravel(), q * 4.0]

    fit = least_squares(
        residual, np.zeros(9), bounds=(-0.28, 0.28), max_nfev=120, ftol=1e-6
    )
    if not fit.success:
        raise ValueError("手部骨长约束拟合未收敛")
    return fit.x.reshape(3, 3)


def reconstruct(template, reference):
    """Use one static medoid, never replay the reference clip's time series."""
    src = reference["points_shoulder_m"]
    ref = int(np.argmin(np.sum((src - np.median(src, axis=0)) ** 2, axis=(1, 2))))
    xyz0 = src[ref]
    wrist = reference["R_shoulder_wrist"][ref]
    bones = reference["R_wrist_bones"][ref]
    span = float(reference["shoulder_span_m"])
    uv = template["shoulder_uv"]
    if (
        uv.shape != (len(template["phase"]), 21, 2)
        or not np.isfinite(uv).all()
        or not span > 0
    ):
        raise ValueError("肩宽或二维手部轨迹无效")
    delta = gaussian_filter1d(uv - uv.mean(0), 1.5, axis=0, mode="wrap") * span
    goals = np.broadcast_to(xyz0, (len(uv), 21, 3)).copy()
    goals[:, :, 0] += delta[:, :, 0]
    goals[:, :, 2] -= delta[:, :, 1]
    wrist_delta = goals[:, 0] - xyz0[0]
    points = xyz0[None] + wrist_delta[:, None]
    rotations = np.empty((len(uv), 15, 3, 3))
    for finger in range(5):
        first = 1 + 4 * finger
        seg = np.diff(xyz0[first : first + 4], axis=0)
        if np.any(np.linalg.norm(seg, axis=1) < 1e-5):
            raise ValueError("参考手型包含退化指节")
        # Preserve palm geometry. Only the segment rotations relative to this
        # static pose vary. MediaPipe does not measure finger twist.
        q = np.stack(
            [
                _fit_finger(p[first], seg, g[first + 1 : first + 4])
                for p, g in zip(points, goals)
            ]
        )
        q = gaussian_filter1d(q, 1.0, axis=0, mode="wrap")
        rot = (
            Rotation.from_rotvec(q.reshape(-1, 3)).as_matrix().reshape(len(q), 3, 3, 3)
        )
        vectors = np.einsum("nfij,fj->nfi", rot, seg)
        points[:, first + 1 : first + 4] = points[:, first : first + 1] + np.cumsum(
            vectors, axis=1
        )
        block = slice(3 * finger, 3 * finger + 3)
        rotations[:, block] = wrist.T @ rot @ wrist @ bones[block]
    distal = np.broadcast_to(np.eye(4), (len(uv), 5, 4, 4)).copy()
    distal[:, :, :3, 3] = points[:, 4::4]
    distal[:, :, :3, :3] = wrist @ rotations[:, 2::3]
    return dict(
        session=template["session"],
        phase=template["phase"],
        period=template["period_s"],
        peaks=template["bounds_s"],
        shoulder_span_m=span,
        points_shoulder_m=points,
        R_shoulder_wrist=np.broadcast_to(wrist, (len(uv), 3, 3)).copy(),
        R_wrist_bones=rotations,
        T_shoulder_distal=distal,
        projected_targets_m=goals,
        reference_index=ref,
        reference_session=reference["session"],
        metric_shoulder_relative_3d=False,
        method="estimated_static_reference_xz",
    )


def check_motion(data, model, addresses):
    q = data["q_rad"]
    if q.shape != (48, 22) or not np.isfinite(q).all():
        raise ValueError("期望 48 × 22 个有效关节值")
    if not np.allclose(data["phase"], np.arange(48) / 48):
        raise ValueError("周期相位不匹配")
    ids = np.searchsorted(model.jnt_qposadr, addresses)
    limits = model.jnt_range[ids]
    if np.any((q < limits[:, 0] - 1e-7) | (q > limits[:, 1] + 1e-7)):
        raise ValueError("存在超限关节")
    steps = np.max(abs(np.roll(q, -1, axis=0) - q), axis=1)
    if steps[-1] > 2 * steps[:-1].max() + 1e-6:
        raise ValueError("周期首尾位置不连续")
    return np.degrees(steps)
