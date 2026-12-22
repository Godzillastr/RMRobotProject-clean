"""Interactive desktop replay of the MuJoCo contact archive from step 4.1."""
import argparse
import os
from pathlib import Path
import sys
from queue import SimpleQueue
import threading
import time

os.environ["MUJOCO_GL"] = "glfw"
import mujoco as mj
import mujoco.viewer
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.massage.bust import replay_xml


def _draw_frame(scn, origin, R, length=0.20, radius=0.004, alpha=0.95):
    """Add RGB = XYZ 3D arrows into MuJoCo viewer user_scn."""
    colors = (
        np.array([0.95, 0.20, 0.20, alpha], dtype=np.float32),  # X: Red
        np.array([0.20, 0.85, 0.25, alpha], dtype=np.float32),  # Y: Green
        np.array([0.20, 0.45, 0.98, alpha], dtype=np.float32),  # Z: Blue
    )
    p0 = np.asarray(origin, dtype=np.float64)
    for k in range(3):
        if scn.ngeom >= scn.maxgeom:
            break
        geom = scn.geoms[scn.ngeom]
        p1 = p0 + float(length) * np.asarray(R[:, k], dtype=np.float64)
        mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), colors[k])
        mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_ARROW, float(radius), p0, p1)
        scn.ngeom += 1


def _draw_thumb(scn, data, pad_local, pad_goal, contact_goal):
    """Visual markers only. The goal stays fixed in the base frame."""
    tip = data.body("right_thumb_link_4")
    pad = tip.xpos + tip.xmat.reshape(3, 3) @ pad_local
    for xyz, radius, rgba in ((contact_goal, .004, [1., .25, .05, 1.]),
                              (pad_goal, .005, [1., .82, .08, .7]),
                              (pad, .003, [.1, 1., .25, 1.])):
        if scn.ngeom >= scn.maxgeom:
            break
        mj.mjv_initGeom(scn.geoms[scn.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                        np.full(3, radius), xyz, np.eye(3).ravel(), np.asarray(rgba, np.float32))
        scn.ngeom += 1
    return float(np.linalg.norm(pad - pad_goal) * 1000.)


def replay_metrics(archive):
    """Show recorded finger loads when available, otherwise wrist offset in task axes."""
    if "finger_load_n" in archive:
        return "Thumb\nIndex\nMiddle\nRing\nLittle", archive["finger_load_n"], "N"
    delta = archive["command_pos_m"] - archive["target_pos_m"]
    offsets_mm = 1000.0 * (delta @ archive["R_base_task"])
    return "Wrist X\nWrist Y\nWrist Z", offsets_mm, "mm"


def replay(path, speed=1.0, *, preview_seconds=None):
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("回放倍速必须为有限正数")
    with np.load(path, allow_pickle=False) as archive:
        model = mj.MjModel.from_xml_string(replay_xml(str(archive["scene_xml"])))
        times, qpos = archive["sim_time_s"], archive["sim_qpos"]
        stages = archive["stage"]
        labels, values, unit = replay_metrics(archive)
        normal = archive["contact_normal_n"]
        thumb = None
        if "thumb_pad_target_m" in archive:
            from modules.offline_grasp.tactile_surface import palmar_pad_points
            thumb = (palmar_pad_points(model)[0], archive["thumb_pad_target_m"], archive["thumb_target_m"])
            normal = archive["normal_force_n"]
        R_task = np.asarray(archive["R_base_task"], dtype=float)
        axis = R_task[:, 0]
    starts = np.r_[0, np.flatnonzero(stages[1:] != stages[:-1]) + 1]
    duration = times[-1] + model.opt.timestep
    data = mj.MjData(model)
    data.qpos[:] = qpos[0]
    mj.mj_forward(model, data)
    origin = model.body("mannequin").pos
    keys = SimpleQueue()
    with mujoco.viewer.launch_passive(model, data, key_callback=keys.put,
                                       show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = origin * .5 + [0, 0, .22]
            window.cam.distance = 1.45
            window.cam.azimuth = np.degrees(np.arctan2(axis[1], axis[0])) + 207
            window.cam.elevation = -23
            window.user_scn.ngeom = 0
            # 基座世界系 Base XYZ（原点 [0,0,0]，红X 绿Y 蓝Z）
            _draw_frame(window.user_scn, np.zeros(3), np.eye(3), length=0.25, radius=0.005)
            # 肩面任务系 {S} XYZ（假人肩部，红=肩轴X 绿=前后Y 蓝=法向Z）
            _draw_frame(window.user_scn, origin, R_task, length=0.12, radius=0.0035)
            axis_count = window.user_scn.ngeom
        started = previous = time.monotonic()
        paused = False
        t = 0.
        while window.is_running():
            now = time.monotonic()
            if preview_seconds is not None and now - started >= preview_seconds:
                break
            if not paused:
                t = (t + (now - previous) * speed) % duration
            previous = now
            while not keys.empty():
                key = keys.get()
                if key == ord(" "):
                    paused = not paused
                elif ord("1") <= key < ord("1") + len(starts):
                    t = times[starts[key - ord("1")]]
                elif key == ord("Z"):
                    with window.lock():
                        window.cam.lookat[:] = origin
                        window.cam.azimuth = np.degrees(np.arctan2(axis[1], axis[0])) + 156
                        window.cam.elevation = -16
                        window.cam.distance = .52
            i = max(0, np.searchsorted(times, t, side="right") - 1)
            with window.lock():
                data.time = times[i]
                data.qpos[:] = qpos[i]
                mj.mj_forward(model, data)
                window.user_scn.ngeom = axis_count
                info = f"Normal: {normal[i]:.2f} N"
                if thumb is not None and i < starts[-1]:
                    error = _draw_thumb(window.user_scn, data, *thumb)
                    info += f"    Thumb pad error: {error:.1f} mm"
            if hasattr(window, "set_texts"):
                window.set_texts([
                    (None, mj.mjtGridPos.mjGRID_TOPLEFT,
                     f"{stages[i]}   {times[i]:.2f} s   {'PAUSED' if paused else f'{speed:g}x'}",
                     info),
                    (None, mj.mjtGridPos.mjGRID_TOPRIGHT, labels,
                     "\n".join(f"{value:.2f} {unit}" for value in values[i])),
                    (None, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                     "Space: pause / play    1-4: stage    Z: shoulder", None),
                ])
            window.sync()
            time.sleep(max(0, 1 / 60 - (time.monotonic() - now)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--preview-seconds", type=float)
    args = parser.parse_args()
    # launch_passive closes GLFW asynchronously on its own daemon thread.
    existing = set(threading.enumerate())
    try:
        replay(args.archive, args.speed, preview_seconds=args.preview_seconds)
    finally:
        for thread in set(threading.enumerate()) - existing:
            if thread.daemon:
                thread.join(timeout=5)
