"""Overlay both Section 7 shoulder estimates on each stationary RGB-D frame.

GaiaHand environment, ffmpeg (libx264), Noto Sans CJK:
    python scripts/compare_shoulder_geometry.py
    python scripts/compare_shoulder_geometry.py --progressive --last 2
    python scripts/compare_shoulder_geometry.py path/to/observation_*.npz -o compare.mp4
"""
import argparse
import csv
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.massage import localize

OUT = ROOT / "workflow/output/rm65_gaia"
CAL = OUT / "massage/20261214/extrinsics.json"
SIZE = (1600, 900)
GOLD, TEAL = "#ffb84c", "#39ead1"
WHITE, MUTED, INK = "#f5f8fc", "#a8bbce", "#091420"
MIN_FRAMES = 10


def recordings(paths, last):
    if paths:
        files = [f for p in paths for f in (sorted(p.glob("observation_*.npz")) if p.is_dir() else [p])]
    else:
        files = sorted((OUT / "massage_mediapipe").glob("*/localization/observation_*.npz"),
                       key=lambda p: p.name)
        last = last or 6
    if not files or any(not f.is_file() or f.suffix != ".npz" for f in files):
        raise ValueError("请指定第 7 节采集的 observation_*.npz 或其所在目录，普通彩色视频缺少深度和位姿。")
    return files[-last:] if last else files


def estimate(source, calibration):
    """Both methods share the exact rough estimate and valid frames."""
    try:
        loc = localize.locate(source, calibration, refine_geometry=True)
    except ValueError as error:
        # Keep a successful baseline visible even when geometry was rejected.
        if isinstance(source, BytesIO):
            source.seek(0)
        try:
            old = localize.locate(source, calibration)
        except ValueError as baseline_error:
            return None, str(baseline_error)
        return dict(old, rough_shoulders_base_m=old["shoulders_base_m"]), str(error)
    return loc, ""


def windows(path, calibration, progressive):
    with np.load(path, allow_pickle=False) as capture:
        rgb = capture["color"]
        if rgb.ndim != 4 or rgb.shape[1:] != (360, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"{path} 需要 640×360 BGR 采集帧")
        n = len(rgb)
        if n < MIN_FRAMES:
            raise ValueError(f"{path} 只有 {n} 帧，定位至少需要 {MIN_FRAMES} 帧")
        if progressive:
            depth = capture["depth_m"]
            meta = {k: capture[k] for k in ("T_base_tcp", "joint", "info")}
            for end in range(MIN_FRAMES, n):
                # No later RGB/depth sample may affect an earlier estimate.
                stream = BytesIO()
                np.savez(stream, color=rgb[:end], depth_m=depth[:end], **meta)
                stream.seek(0)
                yield end, n, rgb[end-1:end], *estimate(stream, calibration)
        yield n, n, rgb[-1:] if progressive else rgb, *estimate(path, calibration)


def pixels(loc, xyz):
    camera = localize.apply(np.linalg.inv(loc["T_base_camera"]), xyz)
    return localize.project(camera, loc["K"], loc["D"])


def measures(loc, error):
    if loc is None:
        return {}
    old = loc["rough_shoulders_base_m"]
    values = dict(valid_frames=int(loc["count"]))
    for i, side in enumerate(("reference", "target")):
        def xyz_fields(name, vector):
            for axis, value in zip("xyz", vector * 1000):
                values[f"{side}_{name}_{axis}_mm"] = round(float(value), 4)
        xyz_fields("old", old[i])
        if not error:
            new = loc["shoulders_base_m"][i]
            xyz_fields("new", new)
            xyz_fields("delta", new - old[i])
            values[f"{side}_shift_mm"] = round(float(np.linalg.norm(new-old[i])*1000), 4)
    return values


@lru_cache(None)
def font(size, bold=False):
    style = "Bold" if bold else "Regular"
    path = Path(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{style}.ttc")
    if path.is_file():
        return ImageFont.truetype(str(path), size, index=2)
    raise FileNotFoundError("需要中文字体 Noto Sans CJK，请安装 fonts-noto-cjk")


def crop(frame, center, wh, size):
    """Crop with an affine map so subpixel landmark positions survive zooming."""
    scale = np.array(size) / wh
    offset = np.array(size) * .5 - center * scale
    affine = np.column_stack((np.diag(scale), offset))
    patch = cv2.warpAffine(frame, affine, size, flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)), lambda p: p * scale + offset


def render(frame, loc, error, *, name, group, groups, index, count, used, progressive):
    canvas = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(canvas)

    def text(x, y, value, size=22, color=WHITE, bold=False, anchor="lm"):
        draw.text((x, y), value, fill=color, font=font(size, bold), anchor=anchor)

    def line(points, color, width=4):
        pts = [tuple(np.rint(p).astype(int)) for p in points]
        draw.line(pts, fill=INK, width=width+4, joint="curve")
        draw.line(pts, fill=color, width=width, joint="curve")

    def mark(p, color, cross=False, r=10):
        x, y = p
        if cross:
            for s in [-1, 1]:
                line([(x-r, y-s*r), (x+r, y+s*r)], color, 4)
        else:
            for radius, c, w in [(r+2, INK, 8), (r, color, 4)]:
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=c, width=w)

    def shoulder_line(points, color, dashed):
        a, b = points
        length = np.linalg.norm(b-a)
        if length <= 32:
            return
        direction = (b-a) / length
        if dashed:
            for start in np.arange(16, length-16, 38):
                end = min(start+23, length-16)
                line([a+start*direction, a+end*direction], color, 5)
        else:
            line([a+16*direction, b-16*direction], color, 5)

    text(32, 46, "双肩定位叠加", 37, bold=True)
    for x, label, color, dashed in [(334, "RTMPose + 局部深度", GOLD, True),
                                     (719, "RTMPose + 肩部点云修正", TEAL, False)]:
        shoulder_line(np.array([[x-16, 47], [x+74, 47]]), color, dashed)
        mark((x+77, 47), color, cross=dashed, r=9)
        text(x+103, 46, label, 23, color, True)
    text(1205, 46, f"采集  {group:02d} / {groups:02d}", 21, MUTED)
    text(1568, 46, f"RGB 帧  {index:02d} / {count:02d}", 21, anchor="rm")
    draw.rectangle((32, 86, 1568, 89), fill="#2a3d51")
    draw.rectangle((32, 86, 32+1536*index/count, 89), fill=TEAL)
    good = loc is not None and not error
    old = pixels(loc, loc["rough_shoulders_base_m"]) if loc else None
    new = pixels(loc, loc["shoulders_base_m"]) if good else None

    # Use one crop and one pixel transform for both estimates. Never offset the
    # lines to separate them visually. Dashes expose exact or partial overlap.
    size = (1536, 448)
    origin = np.array([32, 104])
    if old is None:
        center, width = np.array([320., 180.]), 640.
    else:
        points = np.vstack((old, new)) if good else old
        center = (points.min(axis=0)+points.max(axis=0)) / 2
        width = float(np.clip(max(np.linalg.norm(old[1]-old[0])*1.96,
                                  np.ptp(points[:, 1])*size[0]/(size[1]-150)), 300, 640))
    wh = np.array([width, width*size[1]/size[0]])
    center = np.clip(center, wh/2, [640, 360]-wh/2)
    patch, project = crop(frame, center, wh, size)
    canvas.paste(patch, tuple(origin))
    if old is not None:
        original = project(old)+origin
        if good:
            corrected = project(new)+origin
            shoulder_line(corrected, TEAL, False)
        shoulder_line(original, GOLD, True)
        for i, side in enumerate(("参照肩", "目标右肩")):
            mark(original[i], GOLD, cross=True, r=8)
            if good:
                mark(corrected[i], TEAL, r=11)
            u, v = original[i]
            u = np.clip(u, 96, 1504)
            v = max(v, corrected[i, 1]) if good else v
            v = v+46 if v < 480 else v-46
            draw.rounded_rectangle((u-60, v-20, u+60, v+20), 7, fill=INK)
            text(u, v, side, 21, WHITE, True, "mm")

    if good:
        delta = 1000 * (loc["shoulders_base_m"]-loc["rough_shoulders_base_m"])
        for i, (x, side) in enumerate([(32, "参照肩"), (812, "目标右肩")]):
            draw.rounded_rectangle((x, 574, x+755, 814), 14, fill="#13253a")
            mid = (old[i]+new[i])*.5
            extent = max(34., float(np.abs(new[i]-old[i]).max()*2.2))
            zoom, scale = crop(frame, mid, np.full(2, extent), (216, 216))
            offset = np.array([x+12, 586])
            canvas.paste(zoom, tuple(offset))
            mark(scale(old[i])+offset, GOLD, True, 8)
            mark(scale(new[i])+offset, TEAL, r=10)
            text(x+255, 617, side+"  ·  三维位移", 24, WHITE, True)
            text(x+255, 690, f"{np.linalg.norm(delta[i]):.2f} mm", 44, TEAL, True)
            text(x+255, 763, "基座系", 19, MUTED)
            for j, axis in enumerate("XYZ"):
                text(x+348+132*j, 763, f"{axis} {delta[i,j]:+.2f}", 20)
    else:
        text(32, 625, "无法计算两种方案的位移", 28, GOLD, True)
        for i in range(2):
            text(32, 688+40*i, error[i*56:(i+1)*56], 22)
    text(32, 854, "逐帧累积" if progressive else "整组融合", 21, WHITE, True)
    if loc:
        text(160, 854, f"有效双肩帧  {loc['count']} / {used}", 20, MUTED)
    stamp = re.search(r"(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)", name)
    if stamp:
        text(409, 854, "{}-{}-{}   {}:{}:{}".format(*stamp.groups()), 20, MUTED)
    text(1568, 854, "X、Y、Z 为修正前后的坐标差，单位 mm。位移不代表定位误差。", 20, MUTED, anchor="rm")
    return canvas


def export(files, calibration, output, fps, progressive):
    if output.suffix.lower() != ".mp4" or not 0 < fps <= 60:
        raise ValueError("输出文件需为 .mp4，帧率范围为 (0, 60]")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, written = [], 0
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        movie = Path(tmp) / "comparison.mp4"
        table = movie.with_suffix(".csv")
        command = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "%dx%d" % SIZE, "-framerate", str(fps), "-i", "pipe:0", "-an",
                   "-c:v", "libx264", "-threads", "3", "-crf", "17", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for group, path in enumerate(files, 1):
                print(f"[{group}/{len(files)}] {path.name}", flush=True)
                for used, n, frames, loc, error in windows(path, calibration, progressive):
                    if error:
                        print(f"  {used} 帧，{error}", flush=True)
                    rows.append(dict(source=str(path.resolve()), frames_used=used,
                                     first_video_frame=written+1, last_video_frame=written+len(frames),
                                     status="failed" if error else "ok", reason=error, **measures(loc, error)))
                    for i, frame in enumerate(frames, 1):
                        image = render(frame, loc, error, name=path.name, group=group, groups=len(files),
                                       index=used if progressive else i, count=n, used=used,
                                       progressive=progressive)
                        encoder.stdin.write(image.tobytes())
                        written += 1
        if encoder.returncode:
            raise RuntimeError(f"ffmpeg 编码失败，退出码 {encoder.returncode}")
        with table.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
        table.replace(output.with_suffix(".csv"))
        movie.replace(output)
    print(f"成功对比 {sum(r['status']=='ok' for r in rows)}/{len(rows)} 次，输出 {written} 帧")
    print(output.resolve())
    print(output.with_suffix(".csv").resolve())


def main():
    parser = argparse.ArgumentParser(description="在同一画面叠加第 7 节 RTMPose 原始定位和肩部点云修正，导出 MP4 和 CSV")
    parser.add_argument("inputs", type=Path, nargs="*", help="采集 NPZ 或所在目录，默认最近 6 组")
    parser.add_argument("--last", type=int, help="只比较最后 N 组")
    parser.add_argument("--calibration", type=Path, default=CAL, help="与采集对应的手眼标定 JSON")
    parser.add_argument("--progressive", action="store_true", help="从第 10 帧起逐帧累积重新定位，耗时较长")
    parser.add_argument("--fps", type=float, help="输出回放帧率，整组默认 5，逐帧累积默认 3")
    parser.add_argument("-o", "--output", type=Path, help="输出 MP4 路径，同名 CSV 保存三维坐标与位移")
    args = parser.parse_args()
    if args.last is not None and args.last < 1:
        parser.error("--last 需要正整数")
    cv2.setNumThreads(2)
    mode = "progressive" if args.progressive else "full"
    folder = OUT / "shoulder_comparison" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    export(recordings(args.inputs, args.last), args.calibration, args.output or folder / f"{mode}.mp4",
           args.fps if args.fps is not None else (3 if args.progressive else 5), args.progressive)


if __name__ == "__main__":
    main()
