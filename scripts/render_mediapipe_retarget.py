"""Step 6: compare the estimated 21-point hand with the FK of the same GaiaHand cycle."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from functools import lru_cache

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.massage import motion  # noqa: E402

# One fixed camera per cycle so that camera motion cannot obscure small differences.
VIEWS = (("斜上方", 38, -47), ("拇指侧", 0, -18), ("俯视", 66, -74))
BLUE = "#40decc"
ORANGE = "#ffb356"
TEXT = "#f0f5fc"
MUTED = "#a9bbcf"
BG = "#101c2b"
TIPS = [4, 8, 12, 16, 20]


def _geom(scene, pos, radius, rgb, end=None):
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(
        geom,
        mj.mjtGeom.mjGEOM_SPHERE,
        np.full(3, radius),
        pos,
        np.eye(3).ravel(),
        np.array((*rgb, 1), dtype=np.float32),
    )
    if end is not None:
        mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, radius, pos, end)


def _skeleton(scene, p):
    for start in (1, 5, 9, 13, 17):
        path = [0, *range(start, start + 4)]
        for j, (a, b) in enumerate(zip(path, path[1:])):
            _geom(scene, p[a], 0.0042 - 0.00035 * j, (0.095, 0.68, 0.65), p[b])
    for a, b in [(5, 9), (9, 13), (13, 17)]:
        _geom(scene, p[a], 0.0024, (0.12, 0.47, 0.50), p[b])
    for j, pt in enumerate(p):
        _geom(
            scene,
            pt,
            0.007 if j == 0 else 0.0052,
            (0.73, 0.98, 0.97) if j not in TIPS else (0.05, 0.97, 0.8),
        )


def _panel(renderer, kin, camera, data, i, human):
    base = data["shoulder_in_base_m"]
    renderer.update_scene(kin.data, camera=camera)
    scene = renderer.scene
    if human:
        scene.ngeom = 0
        _skeleton(scene, data["points_shoulder_m"][i] + base)
    # Shoulder reference grid, 20 mm per division, with the origin marked.
    floor = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(
        floor,
        mj.mjtGeom.mjGEOM_BOX,
        np.array([1.0, 1.0, 0.001]),
        base + [0, 0, -0.0602],
        np.eye(3).ravel(),
        np.array([0.075, 0.13, 0.19, 1], np.float32),
    )
    floor.specular = 0
    for x in np.arange(-0.32, 0.321, 0.02):
        for dx, dy in [(0, 1), (1, 0)]:
            p = base + np.array([x * dy, -0.08 + x * dx, -0.059])
            step = np.array([dx, dy, 0]) * 0.32
            _geom(scene, p - step, 0.00033, (0.23, 0.32, 0.39), p + step)
    _geom(scene, base, 0.0038, (0.97, 0.55, 0.30))
    frame = renderer.render()
    frame[~frame.any(axis=2)] = (19, 34, 51)
    return Image.fromarray(frame)


def _model():
    model = mj.MjModel.from_xml_path(str(motion.DEFAULT_URDF))
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 480
    model.vis.quality.offsamples = 4
    model.vis.headlight.ambient[:] = 0.34
    model.vis.headlight.diffuse[:] = 0.67
    model.vis.headlight.specular[:] = 0.16
    for j, body in enumerate(model.geom_bodyid):
        # Hide the arm and duplicate collision geometry. Keep the original hand meshes.
        if model.geom_group[j] != 1 or not model.body(body).name.startswith("right_"):
            model.geom_group[j] = 5
        elif model.body(body).name.endswith("link_4"):
            model.geom_rgba[j, :3] = [1.0, 0.56, 0.13]
    kin = motion.ArmHandKinematics(
        model,
        dict(
            control_names=motion.HAND_NAMES,
            joint_names=list(motion.HAND_NAMES),
            tip_offsets_m=motion.TIP_OFFSETS,
            scale=1.0,
        ),
    )
    return kin


@lru_cache(None)
def _font(size, bold=False):
    weight = "Bold" if bold else "Regular"
    path = Path("/usr/share/fonts/opentype/noto") / f"NotoSansCJK-{weight}.ttc"
    if path.exists():
        return ImageFont.truetype(str(path), size, index=2)
    from matplotlib.font_manager import FontProperties, findfont

    return ImageFont.truetype(
        findfont(FontProperties(family=["Noto Sans CJK SC", "SimHei"])), size
    )


def _label(draw, x, y, text, size=20, color=TEXT, bold=False):
    draw.text((x, y), text, fill=color, anchor="lm", font=_font(size, bold))


def _layout(data, count):
    frame = Image.new("RGB", (1280, 800), BG)
    draw = ImageDraw.Draw(frame)
    _label(draw, 28, 39, "右肩按揉   /   三维运动对比", 29, TEXT, True)
    _label(draw, 419, 42, "同一肩部坐标系   ·   网格间距 20 mm", 18, MUTED)
    _label(draw, 28, 98, "MediaPipe    估计人手骨架", 22, BLUE, True)
    _label(draw, 658, 98, "GaiaHand    重定向关节轨迹", 22, ORANGE, True)
    _label(draw, 28, 603, "拇指尖 Z 位移", 21, TEXT, True)
    _label(draw, 198, 605, "相对各自周期均值  /  mm", 17, MUTED)
    _label(draw, 855, 603, "指尖三维误差", 21, TEXT, True)
    _label(draw, 1058, 605, "当前帧  /  mm", 17, MUTED)
    draw.line((826, 588, 826, 776), fill="#324257", width=2)
    z = (
        np.array([data[k][:, 4, 2] for k in ("points_shoulder_m", "gaia_shoulder_m")])
        * 1e3
    )
    z -= z.mean(axis=1, keepdims=True)
    peak = max(1, int(np.ceil(abs(z).max())))
    for tick in [-peak, 0, peak]:
        y = 694 - 53 * tick / peak
        draw.line((77, y, 790, y), fill="#30455b", width=1)
        _label(draw, 33, y, str(tick), 15, MUTED)
    for j in range(5):
        _label(draw, 61 + 178 * j, 774, f"{j * 25}%", 14, MUTED)
        _label(
            draw,
            866 + 81 * j,
            658,
            ["拇指", "食指", "中指", "无名指", "小指"][j],
            17,
            MUTED,
        )
    x = np.linspace(77, 790, count + 1)
    traces = np.stack(
        (np.broadcast_to(x, (2, len(x))), 694 - 53 * np.c_[z, z[:, 0]] / peak), axis=2
    )
    for curve, c in zip(traces, [BLUE, ORANGE]):
        draw.line([tuple(p) for p in curve], fill=c, width=3, joint="curve")
    return frame, traces, z


def frames(data, repeats):
    kin = _model()
    model = kin.model
    camera = mj.MjvCamera()
    camera.lookat[:] = data["shoulder_in_base_m"] + [-0.021, -0.081, 0.013]
    camera.distance = 0.381
    n = len(data["phase"])
    layout, traces, dz = _layout(data, n)
    errors = (
        np.linalg.norm(
            data["points_shoulder_m"][:, TIPS] - data["gaia_shoulder_m"][:, TIPS],
            axis=2,
        )
        * 1e3
    )
    with mj.Renderer(model, height=440, width=608) as renderer:
        for cycle in range(repeats):
            name, camera.azimuth, camera.elevation = VIEWS[cycle % len(VIEWS)]
            for i, q in enumerate(data["q_rad"]):
                fk = kin.evaluate(q)
                np.testing.assert_allclose(
                    fk["tips"] - data["shoulder_in_base_m"],
                    data["gaia_shoulder_m"][i, TIPS],
                    atol=1e-7,
                )
                mj.mj_forward(model, kin.data)
                frame = layout.copy()
                frame.paste(_panel(renderer, kin, camera, data, i, True), (24, 124))
                frame.paste(_panel(renderer, kin, camera, data, i, False), (648, 124))
                draw = ImageDraw.Draw(frame)
                _label(
                    draw,
                    869,
                    40,
                    f"{name}     周期 {cycle + 1} / {repeats}     相位 {100 * i / n:04.1f}%",
                    21,
                )
                x = traces[0, i, 0]
                draw.line((x, 633, x, 753), fill=TEXT, width=2)
                for row, c in enumerate((BLUE, ORANGE)):
                    y = traces[row, i, 1]
                    draw.ellipse(
                        (x - 6, y - 6, x + 6, y + 6), fill=c, outline=BG, width=1
                    )
                    _label(
                        draw,
                        551 + 128 * row,
                        605,
                        f"{'人手' if not row else 'Gaia'} {dz[row, i]:+.1f}",
                        17,
                        c,
                    )
                for j, err in enumerate(errors[i]):
                    _label(draw, 866 + 81 * j, 700, f"{err:.1f}", 23, TEXT, True)
                _label(draw, 854, 756, "误差以估计的人手轨迹为参考", 16, MUTED)
                yield frame


def render(data, output, repeats, slowdown):
    times, _, _ = motion.playback(data, repeats, slowdown)
    if not np.isfinite(times[-1]) or times[-1] <= 0:
        raise ValueError("错误的示教周期")
    n = len(data["phase"])
    if not np.allclose(data["phase"], np.arange(n) / n) or data["q_rad"].shape != (
        n,
        22,
    ):
        raise ValueError("需要同相位的 22 轴关节轨迹")
    for key in ("points_shoulder_m", "gaia_shoulder_m"):
        if data[key].shape != (n, 21, 3) or not np.isfinite(data[key]).all():
            raise ValueError("两组手部关键点必须是同相位的 21 点三维轨迹")
    fps = 1 / (times[1] - times[0])
    partial = output.with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x800",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(partial),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for frame in frames(data, repeats):
            proc.stdin.write(frame.tobytes())
    if proc.returncode:
        raise RuntimeError("ffmpeg 未能编码三维对比动画")
    partial.replace(output)


def overlay_frames(data, repeats, slowdown, *, target_json=None, located=None):
    """Reproduce the no-Rigid1 shoulder overlay using only this retargeted cycle.

    A saved target can refer to an older motion file. Read the shoulder transform
    only. Both hands and the phase clock must come from the new gaia_motion.npz.
    """
    from modules.massage.localize import apply, check_SE3

    if located is not None and target_json is not None:
        raise ValueError("只能选择一个双肩定位来源")
    if located is not None:
        with np.load(located, allow_pickle=False) as loc:
            pose = check_SE3(loc["T_base_shoulder"])
            shoulders = loc["shoulders_base_m"]
    elif target_json is not None:
        target = json.loads(Path(target_json).read_text(encoding="utf-8"))
        if target.get("units", "m") != "m":
            raise ValueError("双肩位置必须使用米")
        pose = check_SE3(np.asarray(target["T_base_shoulder"], float))
        shoulders = np.asarray(target["shoulders_base_m"], float)
    else:
        pose = np.eye(4)
        shoulders = np.array([[-float(data["shoulder_span_m"]), 0, 0], [0, 0, 0]])
    if shoulders.shape != (2, 3) or not np.isfinite(shoulders).all():
        raise ValueError("左右肩坐标无效")
    transformed = dict(data)
    for key in ("points_shoulder_m", "gaia_shoulder_m"):
        pts = data[key]
        if pts.shape != (len(data["phase"]), 21, 3) or not np.isfinite(pts).all():
            raise ValueError("人手与 GaiaHand 需要相同相位的 21 点轨迹")
        transformed[key] = apply(pose, pts)
    t, h, g = motion.playback(transformed, repeats, slowdown)
    return t, h, g, 1000 * shoulders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--output", type=Path)
    dest.add_argument("--interactive", action="store_true")
    dest.add_argument("--overlay-video", type=Path)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--target-json", type=Path)
    target.add_argument("--located", type=Path)
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--slowdown", type=float, default=2.0)
    args = parser.parse_args()
    with np.load(args.motion, allow_pickle=False) as src:
        data = dict(src)
    if args.interactive or args.overlay_video:
        from modules.offline_grasp.compare_view import show_hands

        t, h, g, line = overlay_frames(
            data,
            args.repeats,
            args.slowdown,
            target_json=args.target_json,
            located=args.located,
        )
        use_base = args.target_json is not None or args.located is not None
        frame = "Base 系" if use_base else "右肩系"
        show_hands(
            t,
            h,
            g,
            fps=1 / (t[1] - t[0]),
            human_label="MediaPipe 估计人手",
            robot_label="GaiaHand 重定向",
            title_prefix=f"{frame} · 示教人手 vs GaiaHand",
            shoulder_line_mm=line if use_base else None,
            shoulder_span_mm=None if use_base else float(data["shoulder_span_m"]) * 1000,
            paused=args.paused,
            save_mp4=args.overlay_video,
        )
    else:
        render(data, args.output, args.repeats, args.slowdown)


if __name__ == "__main__":
    main()
