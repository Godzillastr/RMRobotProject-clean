"""Offline demonstration processing and displays for the MediaPipe notebook."""

import json
import os
from pathlib import Path
import subprocess
import sys

from IPython.display import Video, display
import matplotlib.pyplot as plt
import numpy as np

from scripts import compliant_massage as cm
from . import mediapipe_motion as mp_motion, mediapipe_preview as viz, motion


def read_npz(file):
    with np.load(file, allow_pickle=False) as src:
        return dict(src)


def check_video(video):
    meta = json.loads((video / "metadata.json").read_text(encoding="utf-8"))
    if not meta["capture_ok"] or meta["mode"] != "live" or (meta["width"], meta["height"]) != (640, 360):
        raise ValueError("请检查录制状态、来源与分辨率")
    sources = [video / f"camera_{cam}.{ext}" for cam in "AB" for ext in ("avi", "csv")]
    clocks = {}
    for cam in "AB":
        info = meta["cameras"][cam]
        rows = np.genfromtxt(video / f"camera_{cam}.csv", delimiter=",", names=True, dtype=np.int64)
        if len(rows) != info["frames"] or not np.array_equal(rows["video_index"], np.arange(len(rows))):
            raise ValueError(f"相机 {cam} 帧数或编号异常")
        clocks[cam] = rows["sdk_system_us"]
        print(cam, info["serial"], len(rows), "帧")
    ia, ib = mp_motion.paired_frames(clocks["A"], clocks["B"])
    dt_ms = np.abs(clocks["A"][ia] - clocks["B"][ib]) / 1000
    print(f"配对 {len(ia)} 组，时间差中位数 {np.median(dt_ms):.2f} ms，最大 {dt_ms.max():.2f} ms")

    return clocks, sources, ia, ib


def track(root, video, out, config, retrack):
    clocks, sources, ia, ib = check_video(video)
    tracker = root / "scripts/track_massage_mediapipe.py"
    cache = out / "tracks.npz"
    refresh = retrack or not cache.exists() or any(p.stat().st_mtime_ns > cache.stat().st_mtime_ns
                                                   for p in [*sources, tracker])
    if not refresh:
        tracks = read_npz(cache)
        refresh = str(tracks["session"]) != config.session or not np.array_equal(tracks["window_frames"], config.window)
    if refresh:
        subprocess.run([str(config.mp_python), str(tracker), str(video), str(out), "--window", *map(str, config.window)],
                       cwd=root, check=True)
        tracks = read_npz(cache)
    for cam, idx in zip("AB", (ia, ib)):
        np.testing.assert_array_equal(tracks[cam+"_frame"], idx)
        np.testing.assert_array_equal(tracks[cam+"_sdk_system_us"], clocks[cam][idx])
    keep = tracks["analysis_window"]
    print(f"分析段 {keep.sum()} 对，双视角通过跟踪筛选 {tracks['both_valid'][keep].sum()} 对")
    demo_video = out / "mediapipe.mp4"
    if not demo_video.exists() or demo_video.stat().st_mtime_ns < cache.stat().st_mtime_ns:
        viz.video(video, tracks, demo_video)
    display(Video(filename=str(demo_video), embed=True, width=950))

    return tracks


def extract_cycle(tracks, out):
    keep = tracks["analysis_window"]
    cycle = mp_motion.cycle(tracks)
    np.savez_compressed(out / "cycle_2d.npz", **cycle)
    print(f"{len(cycle['period_per_cycle_s'])} 个完整间隔，中位周期 {cycle['period_s']:.3f} 秒")
    fig, ax = plt.subplots(2, 2, figsize=(12, 4.6), layout="constrained",
                           gridspec_kw={"width_ratios":[2, 1]})
    for r, (cam, tip, name, color) in enumerate([("A", 4, "拇指", "#007f81"), ("B", 12, "中指", "#c75d1c")]):
        y = tracks[cam+"_right_shoulder_delta_px"][:,tip,1]
        ax[r,0].plot(tracks["time_s"][keep], y[keep], color=color)
        idx = tracks["thumb_peaks_pair_index"]
        if r == 0:
            ax[r,0].scatter(tracks["time_s"][idx], y[idx], s=24, color="#9c2840")
        ax[r,0].set(ylabel=f"{cam} · {name} Δy (px)", xlabel="示教时间 (s)")
        j = list(cycle[cam+"_landmarks"]).index(tip)
        ax[r,1].plot(cycle["phase"], cycle[cam+"_cycles_px"][:,:,j,1].T, color=color, alpha=.15)
        ax[r,1].plot(cycle["phase"], cycle[cam+"_right_shoulder_delta_px"][:,j,1], color=color, lw=2)
        ax[r,1].set(xlabel="相位", title=f"每个相位至少 {cycle[cam+'_n_valid'].min()} 个有效周期")
    plt.show()

    return cycle


def reconstruct(cycle, static_pose, out):
    skill = mp_motion.reconstruct(cycle, read_npz(static_pose))
    np.savez_compressed(out / "motion_primitive.npz", **skill)
    print("参考姿态索引", skill["reference_index"], "参考肩宽 (mm)", round(skill["shoulder_span_m"]*1000, 1))
    print("腕与五指尖的估计峰峰幅度 (mm)，列为 X / Y / Z")
    print((1000*np.ptp(skill["points_shoulder_m"][:,[0,4,8,12,16,20]], axis=0)).round(2))

    return skill


def retarget(skill, task, motion_path, session):
    bench = cm.bench
    robot = motion.retarget(skill, task)
    model = bench.hw.load_model()
    addresses = bench.hw.addresses(model, tuple(bench.hw.ARM_NAMES) + tuple(bench.HAND_NAMES))
    steps = mp_motion.check_motion(robot, model, addresses)
    np.savez_compressed(motion_path, **robot, session=session, method=skill["method"],
                        metric_shoulder_relative_3d=False)
    print("关节矩阵", robot["q_rad"].shape, "五指平均拟合误差 (mm)", robot["tip_error_mm"].mean(0).round(2))
    print(f"周期内最大关节步长 {steps[:-1].max():.2f}°，跨周期 {steps[-1]:.2f}°")
    viz.comparison(robot)


def show_motion(root, out, saved_target, config, *, interactive_3d=True, start_paused=False,
                use_demo_shoulder=False, animation_located=None, export_side_by_side=False):
    motion_file = out / "gaia_motion.npz"
    if not motion_file.is_file():
        raise FileNotFoundError("请先运行第 6 节重定向，生成当前示教的 gaia_motion.npz")

    base_cmd = [sys.executable, str(root / "scripts/render_mediapipe_retarget.py"), str(motion_file),
                "--repeats", str(config.repeats), "--slowdown", str(config.slowdown)]
    cmd = base_cmd.copy()
    if not use_demo_shoulder:
        if animation_located is not None:
            cmd += ["--located", str(animation_located)]
        else:
            cmd += ["--target-json", str(saved_target)]

    view_env = os.environ.copy()
    view_env.pop("MPLBACKEND", None)
    window = interactive_3d and (not sys.platform.startswith("linux") or bool(view_env.get("DISPLAY")))
    overlay_video = out / "hand_gaia_overlay.mp4"
    if window:
        cmd.append("--interactive")
        if start_paused:
            cmd.append("--paused")
        print("已选择交互窗口，关闭窗口后继续运行。", flush=True)
    else:
        cmd += ["--overlay-video", str(overlay_video)]
    subprocess.run(cmd, cwd=root, env=view_env, check=True)
    if not window:
        display(Video(filename=str(overlay_video), embed=True, width=800))
    if export_side_by_side:
        comparison_video = out / "hand_gaia_3d.mp4"
        subprocess.run([*base_cmd, "--output", str(comparison_video)], cwd=root, check=True)
        display(Video(filename=str(comparison_video), embed=True, width=1000))


def plot_run(run, out):
    if run is not None:
        log = read_npz(Path(run) / "compliant_run.npz")
        print("执行状态", log["status"], "日志", run)
        if "thumb_target_m" in log:
            print("拇指目标 XYZ (mm)", np.round(1000*log["thumb_target_m"], 1))
            for label, prefix in (("合拢前", "thumb_"), ("合拢后", "thumb_closed_")):
                if prefix+"point_m" in log:
                    print(label, "实测关节推算接触点 XYZ (mm)", np.round(log[prefix+"point_m"]*1000, 1),
                          "接触点 / 指腹误差 (mm)",
                          np.round([log[prefix+"error_m"]*1000, log[prefix+"pad_error_m"]*1000], 2))
        if "filtered_back_force_n" in log:
            close = log["stage"] == cm.bench.STAGE_CLOSE
            if close.any():
                t = log["time_s"][close]
                fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 5), layout="constrained")
                for a, y, label in zip(ax, (log["filtered_back_force_n"], log["back_stiffness_n_m"],
                                            1000*log["back_advance_m"]),
                                       ("腕部贴背反力 (N)", "贴背 K (N/m)", "目标追加 (mm)")):
                    a.plot(t-t[0], y[close])
                    a.set_ylabel(label)
                    a.grid(alpha=.25)
                ax[0].axhline(json.loads(str(log["config_json"]))["back_stop_force_n"], ls="--", color="C3")
                ax[-1].set_xlabel("合拢阶段时间 (s)")
                plt.show()
        cm.plot_compliant_run(log, title="实机 · 腕部受力与柔顺轨迹")
        plt.show()
    else:
        print("未向机器人发送按揉轨迹。离线结果", out)
