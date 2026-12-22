"""Thumb-first geometry and contact checks for the fixed mannequin, in base SI units."""
import numpy as np

from modules.offline_grasp.tactile_surface import (
    distal_collision_vertices, palmar_pad_points, support_point_local,
)
from modules.sim_teleop.scene import FINGERS
from modules.massage.bench import HAND_NAMES
from scripts.rm65_gaia_skeleton_solver import ArmHandKinematics


MAX_LIFT_DEG = 10.
MAX_YAW_DEG = 10.
REQUIRED_HEIGHTS_MM = (0., 12.)


class EarlyFingerContact(RuntimeError):
    """A simulated approach violated a required contact or clearance constraint."""


def pose_grid(lift_range, yaw_range):
    """Try the smallest base-Z yaw correction first, then the least lift."""
    def degrees(bounds, low, high):
        a = np.asarray(bounds, dtype=float)
        if (a.shape != (2,) or not np.isfinite(a).all() or not np.equal(a, np.round(a)).all()
                or not low <= a[0] <= a[1] <= high):
            raise ValueError(f"角度范围须是 {low:g} 至 {high:g}° 内的两个递增整数，可相等")
        return range(int(a[0]), int(a[1]) + 1)

    lifts = degrees(lift_range, 0, MAX_LIFT_DEG)
    yaws = degrees(yaw_range, -MAX_YAW_DEG, MAX_YAW_DEG)
    return [(lift, yaw) for yaw in sorted(yaws, key=abs) for lift in lifts]


def preview_with_clearance(build_plan, simulate, validate, *, height_mm, live):
    """Use one candidate for all heights. Run the requested replay last."""
    replay = float(height_mm)
    if not np.isfinite(replay):
        raise ValueError("回放高度偏差必须为有限值")
    offsets = tuple(h for h in REQUIRED_HEIGHTS_MM if h != replay) + (replay,)
    label = "第 7 节实机起点预演" if live else "第 7 节离线预演"
    rejected = set()
    while True:
        plan = build_plan(offsets, rejected)
        with np.load(plan) as p:
            pose = (float(p["thumb_lift_deg"]), float(p["wrist_yaw_deg"]))
        if pose in rejected:
            raise RuntimeError("规划器重复返回已淘汰的手腕姿态")
        gaps = []
        margins = []
        neck_checks = []
        for i, offset in enumerate(offsets, 1):
            context = f"{label} {i}/{len(offsets)}，肩面偏差 {offset:g} mm"
            print(context, flush=True)
            try:
                log = simulate(plan, offset)
            except EarlyFingerContact as exc:
                rejected.add(pose)
                print(f"肩面偏差 {offset:g} mm，抬角 {pose[0]:g}°、偏航 {pose[1]:g}°，"
                      f"{exc}。重新选择姿态。", flush=True)
                break
            except RuntimeError as exc:
                raise RuntimeError(f"{context}，{exc}") from exc
            if float(log.get("vision_z_error_mm", np.nan)) != offset:
                raise RuntimeError(f"{context}，仿真返回的高度偏差不匹配")
            validate(log)
            gaps.append(float(log["finger_gap_mm"]))
            neck_checks.append(bool(log.get("neck_guard_checked", False)))
            if "cloud_inflation_mm" in log:
                margins.append(float(log["cloud_inflation_mm"]))
            if offset != replay:
                del log  # Keep just the check result while simulating the replay.
        else:
            if margins:
                log["checked_cloud_mm"] = np.array(margins)
            log.update(checked_neck=np.array(neck_checks), checked_heights_mm=np.array(offsets), checked_gaps_mm=np.array(gaps),
                       thumb_lift_deg=pose[0], wrist_yaw_deg=pose[1])
            return plan, log


def verify_live_search(plan, log, approach):
    """Require the same posture and height checks for preliminary and live plans."""
    for key, name in (("descend_speed_scale", "下降速度"), ("finger_clearance_mm", "四指间隙")):
        if key not in approach or key not in plan or float(plan[key]) != approach[key]:
            raise RuntimeError(f"{name}缺失或已改变，请重新运行第 7 节")
    pose = tuple(float(plan.get(k, np.nan)) for k in ("thumb_lift_deg", "wrist_yaw_deg"))
    if (pose not in pose_grid(approach.get("thumb_lift_range"), approach.get("wrist_yaw_range"))
            or pose != (float(log.get("thumb_lift_deg", np.nan)), float(log.get("wrist_yaw_deg", np.nan)))):
        raise RuntimeError("计划姿态与预演不匹配，请重新运行第 7 节")
    heights = np.asarray(log.get("checked_heights_mm", []), float)
    gaps = np.asarray(log.get("checked_gaps_mm", []), float)
    if "cloud_inflation_mm" in approach or "cloud_inflation_mm" in plan:
        radius = float(approach.get("cloud_inflation_mm", np.nan))
        checks = np.asarray(log.get("checked_cloud_mm", []), float)
        gap = float(plan.get("precontact_m", np.nan))
        if (not 0. < radius <= gap*1000 < 25. or radius > approach["finger_clearance_mm"]
                or float(plan.get("cloud_inflation_mm", np.nan)) != radius
                or float(log.get("precontact_m", np.nan)) != gap
                or checks.shape != heights.shape or not np.all(checks == radius)):
            raise RuntimeError("缺少匹配的双高度点云膨胀层和预接触复核，请重新运行第 7 节")
    if (heights.ndim != 1 or gaps.shape != heights.shape or not np.isfinite(heights).all()
            or not set(REQUIRED_HEIGHTS_MM).issubset(heights)
            or not np.isfinite(gaps).all() or np.any(gaps < approach["finger_clearance_mm"])):
        raise RuntimeError("四指间隙未通过 0 和 +12 mm 双高度复核，请重新运行第 7 节")


def verify_neck_search(log):
    heights = np.asarray(log.get("checked_heights_mm", []), float)
    checked = np.asarray(log.get("checked_neck", []))
    if (heights.ndim != 1 or not set(REQUIRED_HEIGHTS_MM).issubset(heights)
            or checked.dtype != bool or checked.shape != heights.shape or not checked.all()):
        raise RuntimeError("缺少双高度肩部区域避碰复核，请重新运行第 7 节")


class CloudLayer:
    """Conservative 3D clearance from measured points, for planning and simulation only."""

    def __init__(self, model, cloud, margin_mm):
        import mujoco as mj
        from scipy.spatial import cKDTree
        self.radius = float(margin_mm) / 1000.
        xyz = np.asarray(cloud, float)
        if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all()
                or not 0. < self.radius < .025):
            raise ValueError("膨胀层需要有效三维点云和小于 25 mm 寻触行程的正间距")
        self.tree = cKDTree(xyz)
        # For unit u, max(v @ u) + radius is a supporting plane of the
        # inflated convex mesh. A finite set bounds it from outside.
        dirs = np.mgrid[-2:3, -2:3, -2:3].reshape(3, -1).T
        dirs = dirs[np.max(np.abs(dirs), axis=1) == 2]
        self.axes = (dirs / np.linalg.norm(dirs, axis=1)[:, None]).T.copy()
        ids, limits, self.names = [], [], []
        for g, body in enumerate(model.geom_bodyid):
            name = model.body(body).name
            if not name.startswith("right_") or not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            if model.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
                raise ValueError(f"膨胀检查不支持碰撞体 {name}")
            mesh = model.mesh(model.geom_dataid[g])
            i = int(mesh.vertadr[0])
            vertices = model.mesh_vert[i:i+int(mesh.vertnum[0])]
            limits.append((vertices @ self.axes).max(axis=0) + self.radius)
            ids.append(g)
            self.names.append(name)
        required = {"right_base_link"} | {f"right_{f}_link_{j}" for f in FINGERS for j in range(1,5)}
        if not required.issubset(self.names):
            raise ValueError("缺少掌部或手指碰撞网格，无法检查膨胀层")
        self.ids = np.array(ids)
        self.bounds = model.geom_rbound[self.ids] + self.radius
        self.limits = np.array(limits)

    def blocked(self, data, contact, *, shift=0.):
        """Only the distal thumb may enter the local contact patch during force seeking."""
        centers = data.geom_xpos[self.ids] + shift
        nearby = self.tree.query_ball_point(centers, self.bounds)
        for i, points in enumerate(nearby):
            if not len(points):
                continue
            xyz = self.tree.data[points]
            if contact is not None and self.names[i] == "right_thumb_link_4":
                xyz = xyz[np.linalg.norm(xyz-contact, axis=1) > .030]
            local = (xyz-centers[i]) @ data.geom_xmat[self.ids[i]].reshape(3,3)
            if np.any(np.all(local @ self.axes < self.limits[i], axis=1)):
                return self.names[i]
        return None


def inflated_candidates(candidates, frame, kin, opened, heights, margin_mm, *,
                        hover=None, outward=None, rejected_links=None):
    """Find a clear pre-contact pose along the outward normal without moving the contact goal."""
    import mujoco as mj
    layer = CloudLayer(kin.model, frame["cloud_base"], margin_mm)
    guard = (CloudLayer(kin.model, frame["neck_guard_base_m"], margin_mm)
             if "neck_guard_base_m" in frame else None)
    up = frame["R_base_surface"][:, 2]
    shifts = [float(h)*.001*up for h in heights]
    kin.evaluate(opened)
    data = mj.MjData(kin.model)
    data.qpos[:] = kin.data.qpos
    mj.mj_fwdPosition(kin.model, data)
    pos = data.geom_xpos.copy()
    axes = data.geom_xmat.reshape(-1,3,3).copy()
    for plan in candidates:
        rot, shift = plan["thumb_rotation_base"], plan["thumb_shift_m"]
        data.geom_xpos[:] = pos @ rot.T + shift
        data.geom_xmat[:] = (rot @ axes).reshape(-1,9)
        if guard is not None:
            # The waypoint and outer approach do not depend on the standoff.
            # Match _hover_and_descent. Full simulated samples are checked later.
            via = .025 * plan["thumb_normal_base"]
            offsets = [via]
            if hover is not None:
                offsets.extend(via + u * (hover-via) + u*u*(3.-2.*u)*outward
                               for u in np.linspace(.1, 1., 10))
            link = next((name for d in offsets for s in shifts
                         if (name := guard.blocked(data, None, shift=d-s))), None)
            if link:
                if rejected_links is not None:
                    rejected_links[link] += 1
                continue
        # Keep 0.1 mm numerical headroom, then search outward in 1 mm steps.
        minimum = max(layer.radius, plan.get("mesh_standoff_m", 0.))
        for gap in np.arange(minimum + .0001, .025, .001):
            delta = gap * plan["thumb_normal_base"]
            if all(not layer.blocked(data, None, shift=delta-s)
                   and (guard is None or not guard.blocked(data, None, shift=delta-s))
                   for s in shifts):
                yield dict(plan, thumb_shift_m=shift+delta, precontact_m=gap,
                           cloud_inflation_mm=float(margin_mm))
                break


def check_cloud_path(plant, frame, action, height_mm, seek_start):
    """Test the simulated hand at each control sample, before allowing finger closure."""
    import mujoco as mj
    model = plant.model
    shift = float(height_mm) * .001 * frame["R_base_surface"][:, 2]
    layer = CloudLayer(model, np.asarray(frame["cloud_base"]) + shift, action["cloud_inflation_mm"])
    if "neck_guard_base_m" in frame:
        check_neck_path(plant, frame, action, height_mm, start=0)
    contact = action["thumb_target_m"] + shift
    data = mj.MjData(model)
    neck = model.geom("neck").id
    from itertools import chain
    for i, qpos in enumerate(chain((row[0] for row in plant.history), (plant.data.qpos,))):
        data.qpos[:] = qpos
        mj.mj_fwdPosition(model, data)
        link = layer.blocked(data, contact if i >= seek_start else None)
        if link:
            raise EarlyFingerContact(f"第 {i} 帧 {link} 进入 {layer.radius*1000:g} mm 点云膨胀层")
        if _distance(model, data, neck, layer.ids) < layer.radius:
            raise EarlyFingerContact(f"第 {i} 帧机械手进入颈部膨胀层")
    return float(action["cloud_inflation_mm"])


def check_neck_path(plant, frame, action, height_mm, *, start):
    """No finger, including the distal thumb, is exempt in the guarded volume."""
    import mujoco as mj
    from itertools import chain, islice
    shift = float(height_mm) * .001 * frame["R_base_surface"][:, 2]
    guard = CloudLayer(plant.model, frame["neck_guard_base_m"] + shift,
                       action["cloud_inflation_mm"])
    data = mj.MjData(plant.model)
    rows = (row[0] for row in islice(plant.history, start, None))
    for i, qpos in enumerate(chain(rows, (plant.data.qpos,)), start):
        data.qpos[:] = qpos
        mj.mj_fwdPosition(plant.model, data)
        link = guard.blocked(data, None)
        if link:
            raise EarlyFingerContact(f"第 {i} 帧 {link} 进入肩线上方障碍或深度未知区域的膨胀层")


def _collision_geoms(model):
    """Use the same collision masks as the shoulder simulation, excluding visuals."""
    shoulder = model.geom("shoulder").id
    links = {}
    for g, body in enumerate(model.geom_bodyid):
        if ((model.geom_contype[g] & model.geom_conaffinity[shoulder])
                or (model.geom_conaffinity[g] & model.geom_contype[shoulder])):
            links.setdefault(model.body(body).name, []).append(g)
    thumb = links.get("right_thumb_link_4")
    fingers = [links.get(f"right_{finger}_link_{i}") for finger in FINGERS[1:] for i in range(1, 5)]
    if not thumb or not all(fingers):
        raise ValueError("仿真模型缺少拇指末节或四指碰撞几何")
    return shoulder, thumb, [g for group in fingers for g in group]


def _distance(model, data, shoulder, geoms):
    import mujoco as mj
    distances = [mj.mj_geomDistance(model, data, g, shoulder, .20, None) for g in geoms]
    if not np.isfinite(distances).all():
        raise ValueError("肩面距离计算无效")
    return min(distances)


def screened_targets(frame, kin, q, opened, poses, offsets_mm, clearance_mm, inflation_mm=None):
    """Cheap pre-IK screen at predicted thumb contact. Full descent is checked in simulation."""
    import mujoco as mj
    from modules.massage.contact_sim import make_scene

    model, fixed_hand, _ = make_scene(frame, 0., thumb_first=True)
    fixed_hand.evaluate(np.r_[q[:10], opened[4:]])
    data = fixed_hand.data
    mj.mj_forward(model, data)
    shoulder, tip, others = _collision_geoms(model)
    center = data.geom_xpos[shoulder].copy()
    axes = data.geom_xmat[shoulder].reshape(3, 3).copy()
    up = frame.get("R_base_surface", frame["R_base_task"])[:, 2]
    centers = [center + up * (mm / 1000.) for mm in offsets_mm]
    for lift, yaw in poses:
        candidate = target(frame, kin, q, opened, lift, yaw)
        rot = candidate["thumb_rotation_base"]
        shift = candidate["thumb_shift_m"]
        normal = candidate["thumb_normal_base"]
        # Express the shoulder mesh in the unchanged hand frame. This scratch
        # MjData is used only for distance queries, never for a physics step.
        data.geom_xmat[shoulder] = (rot.T @ axes).ravel()
        for height, location in zip(offsets_mm, centers):
            origin = rot.T @ (location - shift)
            direction = rot.T @ normal
            # Find the first thumb contact and the clearance boundary separately.
            # The convex shoulder mesh can bridge holes between measured points.
            def distance_at(offset):
                data.geom_xpos[shoulder] = origin - offset * direction
                return _distance(model, data, shoulder, tip)

            def boundary(required):
                low, high = 0., .025
                for _ in range(12):
                    mid = (low + high) / 2.
                    if distance_at(mid) > required:
                        high = mid
                    else:
                        low = mid
                return low, high

            end_distance = distance_at(0.)
            start_distance = distance_at(.025)
            if start_distance <= 0.:
                if inflation_mm is not None:
                    break
                continue
            if end_distance <= 0.:
                contact, _ = boundary(0.)
                data.geom_xpos[shoulder] = origin - contact * direction
                if _distance(model, data, shoulder, others) * 1000. < clearance_mm:
                    break
            if inflation_mm is not None:
                # The nominal mesh must clear the margin. In the shifted stress
                # test, require a contact-free endpoint as well as the cloud check.
                required = inflation_mm / 1000. if height == 0. else 0.
                if start_distance <= required:
                    break
                if end_distance <= required:
                    _, safe = boundary(required)
                    candidate["mesh_standoff_m"] = max(candidate.get("mesh_standoff_m", 0.), safe)
        else:
            yield candidate


def check_simulated_clearance(plant, clearance_mm):
    """Check sampled positions through the stop tick, including admittance displacement."""
    import mujoco as mj
    model = plant.model
    shoulder, _, fingers = _collision_geoms(model)
    data = mj.MjData(model)
    # Recompute the final geometry too: mj_step advances qpos after evaluating contacts.
    from itertools import chain
    gap = np.inf
    for qpos in chain((row[0] for row in plant.history), (plant.data.qpos,)):
        data.qpos[:] = qpos
        mj.mj_fwdPosition(model, data)
        gap = min(gap, _distance(model, data, shoulder, fingers))
    gap *= 1000.
    if gap < clearance_mm:
        raise EarlyFingerContact(f"合拢前四指最小间隙 {gap:.2f} mm，要求至少 {clearance_mm:g} mm")
    return gap


def kinematics(model):
    return ArmHandKinematics(model, dict(control_names=HAND_NAMES,
        tip_offsets_m=dict(zip(FINGERS, palmar_pad_points(model)))))


def vector(value, size):
    a = np.asarray(value, float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError("拇指检查缺少有效的关节、位置或六维力数据")
    return a


def unit(value):
    n = vector(value, 3)
    if abs(np.linalg.norm(n) - 1.) > 1e-5:
        raise ValueError("拇指局部法向无效")
    return n


def points(kin, q, normal):
    """Anatomical pad centre and load-facing point on the distal collision mesh."""
    state = kin.evaluate(vector(q, 22))
    rot = state["bones"][2]
    verts = distal_collision_vertices(kin.model)[0]
    support = support_point_local(verts, -rot.T @ unit(normal), temperature_m=.0003)
    return state["tips"][0], state["distal"][0] + rot @ support


def target(frame, kin, q, hand_open, lift_deg, wrist_yaw_deg=0.):
    if not frame.get("used_cloud") or "finger_normals_base" not in frame:
        raise ValueError("缺少拇指局部点云或法向")
    n = unit(frame["finger_normals_base"][0])
    pad, contact = points(kin, q, n)
    cloud = np.asarray(frame.get("cloud_base"), float)
    if cloud.ndim != 2 or cloud.shape[1] != 3:
        raise ValueError("肩部点云无效")
    cloud = cloud[np.isfinite(cloud).all(axis=1)]
    # Project onto the local patch *along the thumb normal*. A single nearest
    # point can be an outlier, or belong to another part of the shoulder.
    diff = cloud - contact
    depth = diff @ n
    tangent = np.linalg.norm(diff - depth[:, None]*n, axis=1)
    z = depth[(tangent <= .015) & (np.abs(depth) <= .05)]
    if len(z) < 8:
        raise ValueError("拇指目标附近点云不足，无法规划接触点")
    z = z[np.abs(z - np.median(z)) <= .006]
    if len(z) < 8:
        raise ValueError("拇指目标附近点云离散过大")
    delta = n * np.median(z)
    if np.linalg.norm(delta) > .025:
        raise ValueError("拇指预定位所需修正超过 25 mm，请检查手型和点云")
    # Pivot about the planned contact to lift the open fingers. Recompute the
    # distal support after rotation so the shoulder target does not move.
    from scipy.spatial.transform import Rotation
    if not np.isfinite(lift_deg) or not 0 <= lift_deg <= MAX_LIFT_DEG:
        raise ValueError("四指抬起角度超出 0–10° 范围")
    opened = kin.evaluate(np.r_[q[:10], hand_open[4:]])
    axis = np.cross(opened["tips"][1:].mean(axis=0) - contact, [0., 0., 1.])
    if np.linalg.norm(axis) < 1e-6:
        raise ValueError("无法确定张开四指的抬起方向")
    rot = Rotation.from_rotvec(np.deg2rad(lift_deg) * axis / np.linalg.norm(axis)).as_matrix()
    if not np.isfinite(wrist_yaw_deg) or abs(wrist_yaw_deg) > MAX_YAW_DEG:
        raise ValueError("手腕偏航角超出 ±10° 范围")
    rot = Rotation.from_euler("z", wrist_yaw_deg, degrees=True).as_matrix() @ rot
    _, support = points(kin, q, rot.T @ n)
    goal = contact + delta
    return dict(thumb_target_m=goal, thumb_pad_target_m=goal + rot @ (pad-support),
                thumb_normal_base=n, thumb_lift_deg=lift_deg, wrist_yaw_deg=wrist_yaw_deg,
                thumb_rotation_base=rot,
                thumb_shift_m=goal - rot @ support)


def measure(point, goal, normal, tcp, wrench, *, tolerance, moment_tolerance, threshold):
    """All vectors in base frame. Wrench moment is about TCP, before deadband."""
    point, goal, tcp = (vector(x, 3) for x in (point, goal, tcp))
    n = unit(normal)
    w = vector(wrench, 6)
    force = w[:3]
    fn = float(force @ n)
    delta = point - goal
    gap = float(delta @ n)
    distance = float(np.linalg.norm(delta))
    tangent = float(np.linalg.norm(delta - gap*n))
    residual = np.linalg.norm(w[3:] - np.cross(point - tcp, force))
    lever = float(residual / max(np.linalg.norm(force), 1e-9))
    return dict(error_m=distance, normal_error_m=gap, tangent_error_m=tangent,
                force_n=fn, moment_error_m=lever, arrived=distance <= tolerance,
                passed=distance <= tolerance and fn > threshold and lever <= moment_tolerance)


class ThumbCheck:
    """Feedback checkpoints outside the servo loop; command guard during closure."""

    def __init__(self, action, frame, cfg, model):
        self.cfg = cfg
        self.log = {}
        self.kin = kinematics(model)
        self.n = unit(action["thumb_normal_base"])
        self.goal = vector(action["thumb_target_m"], 3)
        self.pad_goal = vector(action["thumb_pad_target_m"], 3)
        self.start = int(action["thumb_preshape_start"])
        self.log.update(thumb_target_m=self.goal, thumb_pad_target_m=self.pad_goal,
                        thumb_normal_base=self.n, thumb_passed=False, thumb_closed_passed=False)
        _, descend, close, massage, _ = action["stage_frames"]
        rows = action["qpos"][:, self.kin.addresses]
        starts = np.flatnonzero(action["stage"][1:] != action["stage"][:-1]) + 1
        if (not np.array_equal(starts, [descend, close, massage])
                or not 0 <= self.start < descend < close < massage < len(rows)
                or not np.allclose(rows[self.start:descend+1,:6], rows[descend,:6], atol=1e-6, rtol=0)
                or not np.allclose(rows[:close+1,10:], rows[0,10:], atol=1e-6, rtol=0)
                or not np.allclose(rows[descend:massage+1,6:10], rows[massage,6:10], atol=1e-6, rtol=0)
                or not np.allclose(self.n, frame["finger_normals_base"][0], atol=1e-6, rtol=0)):
            raise ValueError("拇指预成型轨迹或局部法向不匹配")
        pad, tip = points(self.kin, rows[close], self.n)
        self.gap = float(action.get("precontact_m", 0.))
        if "cloud_inflation_mm" in action or "precontact_m" in action:
            margin = float(action.get("cloud_inflation_mm", np.nan)) / 1000.
            if not 0. < margin <= self.gap < min(.025, cfg.normal_follow_limit_m or 0.):
                raise ValueError("膨胀层、预接触距离或寻触行程不匹配")
            self.log["precontact_m"] = self.gap
        delta = self.gap * self.n
        if max(np.linalg.norm(pad-self.pad_goal-delta), np.linalg.norm(tip-self.goal-delta)) > 1e-5:
            raise ValueError("规划的拇指落点与腕部轨迹不一致")

    def verify(self, q, tcp_pose, wrench, *, closed=False):
        pad, point = points(self.kin, q, self.n)
        cfg = self.cfg
        result = measure(point, self.goal, self.n, tcp_pose[:3, 3], wrench,
                         tolerance=cfg.thumb_tolerance_m,
                         moment_tolerance=cfg.thumb_moment_tolerance_m,
                         threshold=cfg.touch_stop_force_n)
        pad_error = float(np.linalg.norm(pad - self.pad_goal))
        result.update(point_m=point, pad_m=pad, pad_error_m=pad_error, joint=q.copy())
        result["arrived"] = bool(result["arrived"] and pad_error <= cfg.thumb_tolerance_m)
        # After other fingers engage the single-contact moment model no longer applies.
        if closed:
            result["passed"] = result["arrived"]
        else:
            result["passed"] = bool(result["passed"] and result["arrived"])
        prefix = "thumb_closed_" if closed else "thumb_"
        self.log.update({prefix + key: value for key, value in result.items()})
        msg = (f"拇指{'合拢后' if closed else '合拢前'} 指腹误差 {pad_error*1000:.1f} mm，"
               f"接触点误差 {result['error_m']*1000:.1f} mm，"
               f"法向 {result['normal_error_m']*1000:+.1f} mm，"
               f"切向 {result['tangent_error_m']*1000:.1f} mm")
        if not closed:
            msg += (f"，腕部沿拇指法向反力 {result['force_n']:.2f} N，"
                    f"力矩等效偏差 {result['moment_error_m']*1000:.1f} mm")
        if not result["passed"]:
            raise RuntimeError(msg + "，未通过检查，停止动作")
        print(msg + "，检查通过", flush=True)
        self.local = (np.stack([point, pad]) - tcp_pose[:3, 3]) @ tcp_pose[:3, :3]
        self.goals = np.stack([self.goal, self.pad_goal])

    def guard(self, pose):
        # The thumb joints stay fixed during closure. Check commanded geometry
        # before sending each wrist update; re-read both devices before massage.
        points = self.local @ pose[:3, :3].T + pose[:3, 3]
        error = np.linalg.norm(points - self.goals, axis=1).max()
        if not np.isfinite(error) or error > self.cfg.thumb_tolerance_m:
            raise RuntimeError(f"合拢时拇指预计偏离目标 {error*1000:.2f} mm，停止按揉")


def from_plan(action, frame, cfg, model):
    if cfg.thumb_tolerance_m is None and "thumb_target_m" not in action:
        return None
    if ("thumb_target_m" not in action or not frame.get("used_cloud")
            or not all(x is not None and np.isfinite(x) and x > 0 for x in
                       (cfg.thumb_tolerance_m, cfg.thumb_moment_tolerance_m, cfg.touch_stop_force_n,
                        cfg.back_stop_force_n, cfg.descend_force_magnitude_n, cfg.back_soften_s))
            or frame.get("palmar") or "dual_budget_n" in frame or cfg.tactile_four_finger_adapt):
        raise ValueError("需要重新生成带点云拇指目标的完整预演计划")
    return ThumbCheck(action, frame, cfg, model)
