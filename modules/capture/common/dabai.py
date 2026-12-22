"""DaBai DCW worker. Run with the Python interpreter matching the Orbbec SDK."""
import argparse
import csv
import json
import math
from pathlib import Path
import select
import sys
import time

import cv2
import numpy as np

if __package__:
    from .shoulder_preview import ShoulderPreview
else:
    from shoulder_preview import ShoulderPreview


def save_calibration(pipe, color, depth, path=Path("camera_calibration.json")):
    calibration = {}
    for name, profile in (("color", color), ("depth", depth)):
        intr = profile.get_intrinsic()
        dist = profile.get_distortion()
        calibration[name + "_intr"] = {k: getattr(intr, k) for k in ("width", "height", "fx", "fy", "cx", "cy")}
        calibration[name + "_dist"] = {k: getattr(dist, k) for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")}
        if any(not math.isfinite(v) for v in (*calibration[name + "_intr"].values(),
                                              *calibration[name + "_dist"].values())):
            raise ValueError("相机返回无效内参或畸变系数")
        if min(calibration[name + "_intr"][k] for k in ("width", "height", "fx", "fy")) <= 0:
            raise ValueError("相机返回无效内参")
    extrinsic = pipe.get_camera_param().transform
    transform = np.eye(4)
    transform[:3, :3] = extrinsic.rot
    transform[:3, 3] = np.asarray(extrinsic.transform) / 1000.
    rotation = transform[:3, :3]
    if (not np.isfinite(transform).all() or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or
            not np.isclose(np.linalg.det(rotation), 1., atol=1e-4)):
        raise ValueError("相机返回无效的深度到彩色外参")
    calibration["T_color_depth"] = transform.tolist()
    path.write_text(json.dumps(calibration, indent=2, allow_nan=False))


def camera_frames(color_only=False):
    if not Path("/dev/bus/usb").exists():
        raise RuntimeError("无法访问 USB，请在本机运行并检查相机权限")
    sys.path.append(str(Path.home() / "pyorbbecsdk/install/lib"))
    import pyorbbecsdk as ob

    pipe = ob.Pipeline()
    config = ob.Config()
    depth = pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()
    width, height, fps = depth.get_width(), depth.get_height(), depth.get_fps()
    color = pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR).get_video_stream_profile(
        width, height, ob.OBFormat.RGB, fps)
    config.enable_stream(color)
    if not color_only:
        config.enable_stream(depth)
    pipe.start(config)
    try:
        if not color_only:
            try:
                save_calibration(pipe, color, depth)
            except Exception as exc:
                print(f"无法保存 RGB-D 标定，三维肩部预览不可用：{exc}", file=sys.stderr, flush=True)
        while True:
            frames = pipe.wait_for_frames(200)
            received = time.perf_counter_ns()
            unix = time.time_ns()
            if frames is None:
                yield None
                continue
            streams = [("color", frames.get_color_frame())]
            if not color_only:
                streams.append(("depth", frames.get_depth_frame()))
            for kind, frame in streams:
                if frame is None:
                    continue
                # SDK host timestamps precede frame aggregation and disk I/O.
                system_us = frame.get_system_timestamp_us()
                age = unix - system_us * 1000
                if not -1_000_000 <= age <= 2_000_000_000:
                    raise RuntimeError(f"SDK 系统时间异常 {system_us} us，主机 {unix} ns")
                if kind == "color":
                    data = cv2.cvtColor(frame.get_data().reshape(height, width, 3), cv2.COLOR_RGB2BGR)
                    scale = None
                else:
                    data = np.frombuffer(frame.get_data(), np.uint16).reshape(height, width)
                    scale = frame.get_depth_scale()
                yield (kind, received - age, received, unix, frame.get_index(),
                       frame.get_timestamp_us(), system_us, scale, fps, data)
    finally:
        pipe.stop()


def demo_frames(color_only=False):
    start = time.perf_counter_ns()
    index = 0
    while True:
        time.sleep(max(0, (start - time.perf_counter_ns()) / 1e9 + index / 30))
        now, unix = time.perf_counter_ns(), time.time_ns()
        image = np.zeros((360, 640, 3), np.uint8)
        cv2.putText(image, f"DEMO {index}", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
        stamps = now, now, unix, index, None, None
        yield "color", *stamps, None, 30, image
        if not color_only:
            yield "depth", *stamps, 1., 30, np.full((360, 640), 500 + index % 500, np.uint16)
        index += 1


def record(args):
    if not args.color_only:
        Path("depth").mkdir()
    source = (demo_frames if args.demo else camera_frames)(args.color_only)
    writer = None
    latest = {}
    last_color_stamp = None
    has_calibration = None
    shoulders = None
    counts = {"color": 0} if args.color_only else {"color": 0, "depth": 0}
    window = "Video recording" if args.color_only else "RGB + Depth"
    start = time.monotonic()
    last = dict.fromkeys(counts, start)
    try:
        if args.preview and args.shoulder_python:
            try:
                shoulders = ShoulderPreview(args.shoulder_python)
            except OSError as exc:
                print(f"无法启动肩部识别：{exc}", file=sys.stderr, flush=True)
        with open("camera.csv", "x", buffering=1, newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow("kind index monotonic_ns received_monotonic_ns received_unix_ns sdk_index device_us system_us scale_mm fps width height".split())
            for frame in source:
                now = time.monotonic()
                if args.duration and now - start >= args.duration:
                    break
                if not args.duration and select.select([sys.stdin], [], [], 0)[0]:
                    break  # parent's pipe closed
                for key, stamp in last.items():
                    if now - stamp > 5:
                        raise RuntimeError(f"相机 {key} 超过 5 秒无数据")
                if frame is None:
                    continue
                kind, *timestamps, scale, fps, image = frame
                last[kind] = now
                h, w = image.shape[:2]
                index = counts[kind]
                if kind == "color":
                    if writer is None:
                        writer = cv2.VideoWriter("color.avi", cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
                        if not writer.isOpened():
                            raise IOError("无法创建 color.avi")
                    writer.write(image)
                elif not cv2.imwrite(f"depth/{index:08d}.png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise IOError("深度图写入失败")
                rows.writerow([kind, index, *timestamps, scale, fps, w, h])
                counts[kind] += 1
                if args.preview:
                    latest[kind] = image
                    if kind == "color":
                        last_color_stamp = timestamps[0]
                        if has_calibration is None:
                            has_calibration = Path("camera_calibration.json").is_file()
                        if shoulders is not None and not shoulders.failed and not has_calibration:
                            shoulders.submit(image)
                    if args.color_only:
                        preview = shoulders.draw(image) if shoulders is not None else image
                    elif kind == "depth" and "color" in latest:
                        heat = cv2.applyColorMap(cv2.convertScaleAbs(image, alpha=scale * 255 / 2000), cv2.COLORMAP_TURBO)
                        heat[image == 0] = 0
                        color = latest["color"]
                        if shoulders is not None:
                            if has_calibration and not shoulders.failed:
                                delta_ms = abs(timestamps[0] - last_color_stamp) / 1e6
                                if delta_ms <= args.shoulder_max_delta_ms:
                                    shoulders.submit(color, image, scale)
                                else:
                                    shoulders.submit(color)
                            color = shoulders.draw(color)
                        preview = np.hstack((color, heat))
                    else:
                        continue
                    cv2.imshow(window, preview)
                    if cv2.waitKey(1) in (27, ord("q")):
                        break
                    try:
                        # GTK does not implement WND_PROP_VISIBLE.
                        visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
                        if visible < 0:
                            visible = cv2.getWindowProperty(window, cv2.WND_PROP_AUTOSIZE)
                        if visible <= 0:
                            break
                    except cv2.error:
                        # Some HighGUI backends raise after the window is closed.
                        break
    finally:
        if writer is not None:
            writer.release()
        source.close()
        if shoulders is not None:
            shoulders.close()
        if args.preview:
            cv2.destroyAllWindows()
    print(counts, flush=True)
    if not all(counts.values()):
        raise RuntimeError("未获得启用的相机数据流")
    video = cv2.VideoCapture("color.avi")
    try:
        if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != counts["color"]:
            raise IOError("视频帧数与索引不一致")
    finally:
        video.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--color-only", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--shoulder-python")
    parser.add_argument("--shoulder-max-delta-ms", type=float, default=30.)
    parser.add_argument("--duration", type=float)
    record(parser.parse_args())
