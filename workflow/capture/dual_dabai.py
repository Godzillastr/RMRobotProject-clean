#!/usr/bin/env python3
"""Record two Orbbec DaBai color streams with a shared host clock."""
import argparse
from contextlib import ExitStack, contextmanager
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import signal
import sys
from threading import Event, Thread
import time

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from modules.capture.common.dabai import save_calibration
from modules.capture.common.shoulder_preview import ShoulderPreview

DEFAULT_OUTPUT = ROOT / "workflow/output/capture/dual_dabai"
WINDOW = "DaBai A + B"


def discover():
    if not Path("/dev/bus/usb").is_dir():
        raise RuntimeError("无法访问 USB，请在连接大白相机的本机终端运行")
    sys.path.append(str(Path.home() / "pyorbbecsdk/install/lib"))
    try:
        import pyorbbecsdk as sdk
    except ImportError as exc:
        raise RuntimeError("无法加载 Orbbec SDK，请用 /usr/bin/python3 -s 运行并检查 SDK 安装") from exc
    context = sdk.Context()
    devices = context.query_devices()
    found = {}
    for index in range(devices.get_count()):
        device = devices.get_device_by_index(index)
        info = device.get_device_info()
        found[info.get_serial_number()] = (info.get_name(), device)
    return sdk, context, found


@contextmanager
def color_stream(sdk, device, width, height, fps, calibration_path):
    pipeline = sdk.Pipeline(device)
    profiles = pipeline.get_stream_profile_list(sdk.OBSensorType.COLOR_SENSOR)
    profile = profiles.get_video_stream_profile(width, height, sdk.OBFormat.RGB, fps)
    config = sdk.Config()
    config.enable_stream(profile)
    if calibration_path is not None:
        depth_profiles = pipeline.get_stream_profile_list(sdk.OBSensorType.DEPTH_SENSOR)
        depth_profile = depth_profiles.get_default_video_stream_profile()
        config.enable_stream(depth_profile)
    pipeline.start(config)

    def read():
        frames = pipeline.wait_for_frames(200)
        received_ns, unix_ns = time.monotonic_ns(), time.time_ns()
        frame = frames.get_color_frame() if frames is not None else None
        if frame is None:
            return None
        rgb = frame.get_data().reshape(height, width, 3)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        color_stamp = frame.get_system_timestamp_us()
        depth = frames.get_depth_frame() if calibration_path is not None else None
        image_depth, scale = None, 0.
        if depth is not None and abs(depth.get_system_timestamp_us() - color_stamp) <= 30_000:
            scale = depth.get_depth_scale()
            if math.isfinite(scale) and scale > 0:
                image_depth = np.frombuffer(depth.get_data(), np.uint16).reshape(
                    depth.get_height(), depth.get_width()).copy()
        timestamps = (received_ns, unix_ns, frame.get_index(), frame.get_timestamp_us(), color_stamp)
        return bgr, timestamps, image_depth, scale

    try:
        if calibration_path is not None:
            try:
                save_calibration(pipeline, profile, depth_profile, calibration_path)
            except Exception as exc:
                print(f"无法保存 {calibration_path.name}，该路肩部预览只显示二维：{exc}",
                      file=sys.stderr, flush=True)
        yield read
    finally:
        pipeline.stop()


def demo_stream(label, width, height, fps):
    index = 0
    started = time.monotonic()

    def read():
        nonlocal index
        time.sleep(max(0, started + index / fps - time.monotonic()))
        received_ns, unix_ns = time.monotonic_ns(), time.time_ns()
        image = np.full((height, width, 3), (45, 75, 135) if label == "A" else (135, 75, 45), np.uint8)
        cv2.putText(image, f"DEMO {label} {index}", (10, min(50, height - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        index += 1
        return image, (received_ns, unix_ns, index - 1, None, None), None, 0.

    return read


class Recording:
    def __init__(self, label, serial, name, directory, args, stop, errors):
        self.label, self.serial, self.name = label, serial, name
        self.path = directory / f"camera_{label}.avi"
        self.args, self.stop, self.errors = args, stop, errors
        self.latest = None
        self.shoulders = None
        self.calibration = self.path.with_name(f"camera_{label}_calibration.json")
        self.count = 0

    def run(self, sdk, device, ready, begin):
        try:
            with ExitStack() as stack:
                if self.args.demo:
                    read = demo_stream(self.label, self.args.width, self.args.height, self.args.fps)
                else:
                    read = stack.enter_context(color_stream(
                        sdk, device, self.args.width, self.args.height, self.args.fps,
                        None if self.args.no_preview or self.args.no_shoulders else self.calibration))
                if not self.args.no_preview and not self.args.no_shoulders and not self.args.demo:
                    try:
                        self.shoulders = ShoulderPreview(self.args.shoulder_python, self.calibration)
                        stack.callback(self.shoulders.close)
                    except OSError as exc:
                        print(f"相机 {self.label} 无法启动肩部识别：{exc}", file=sys.stderr, flush=True)
                calibrated = self.calibration.is_file()
                clock = stack.enter_context(self.path.with_suffix(".csv").open("x", newline="", buffering=1))
                rows = csv.writer(clock)
                rows.writerow(("video_index", "host_monotonic_ns", "host_unix_ns",
                               "sdk_index", "device_us", "sdk_system_us"))
                writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"MJPG"), self.args.fps,
                                         (self.args.width, self.args.height))
                stack.callback(writer.release)
                if not writer.isOpened():
                    raise OSError(f"无法创建 {self.path.name}")
                ready.put(self.label)
                while not self.stop.is_set() and not begin.wait(0.1):
                    pass
                last_frame = time.monotonic()
                while not self.stop.is_set():
                    frame = read()
                    if frame is None:
                        if time.monotonic() - last_frame > 5:
                            raise RuntimeError("超过 5 秒未收到彩色帧")
                        continue
                    last_frame = time.monotonic()
                    image, timestamps, depth, scale = frame
                    writer.write(image)
                    rows.writerow((self.count, *timestamps))
                    self.count += 1
                    self.latest = image
                    if self.shoulders is not None and not self.shoulders.failed:
                        self.shoulders.submit(image, depth if calibrated else None, scale)
        except Exception as exc:
            self.errors.put(f"相机 {self.label} ({self.serial})：{exc}")
            self.stop.set()

    def preview(self):
        image = self.latest
        if image is None:
            image = np.zeros((self.args.height, self.args.width, 3), dtype=np.uint8)
            cv2.putText(image, "Waiting for color frames", (8, min(55, self.args.height - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        elif self.shoulders is not None:
            image = self.shoulders.draw(image)
        else:
            image = image.copy()
        cv2.putText(image, f"{self.label}  {self.serial}", (8, self.args.height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 240, 255), 2)
        return image

    def verify(self):
        video = cv2.VideoCapture(str(self.path))
        try:
            if not self.count or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != self.count:
                self.errors.put(f"相机 {self.label} 的视频帧数与索引不一致，或没有录到视频")
        finally:
            video.release()


def save_session(args, selected, sdk):
    directory = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True)
    print(f"录制目录：{directory.resolve()}", flush=True)
    stop, begin = Event(), Event()
    errors = SimpleQueue()
    cameras = [Recording(label, serial, name, directory, args, stop, errors)
               for label, (serial, name, _) in zip(("A", "B"), selected)]
    # Start both streams, then release both recording loops together.
    ready = SimpleQueue()
    threads = [Thread(target=camera.run, args=(sdk, item[2], ready, begin), name=f"camera-{camera.label}")
               for camera, item in zip(cameras, selected)]

    def stop_requested(_signal, _frame):
        stop.set()

    previous = {sig: signal.signal(sig, stop_requested) for sig in (signal.SIGINT, signal.SIGTERM)}
    started = datetime.now(timezone.utc).isoformat()
    try:
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + 15
        started_cameras = 0
        while not stop.is_set() and started_cameras < len(cameras):
            try:
                ready.get(timeout=.1)
                started_cameras += 1
            except Empty:
                if time.monotonic() > deadline:
                    raise RuntimeError("等待两台相机启动超时")
        start = time.monotonic()
        begin.set()
        while not stop.is_set():
            if args.duration is not None and time.monotonic() - start >= args.duration:
                break
            if args.no_preview:
                stop.wait(.04)
                continue
            cv2.imshow(WINDOW, np.hstack([camera.preview() for camera in cameras]))
            if cv2.waitKey(1) in (27, ord("q")):
                break
            try:
                visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
                if visible < 0:  # GTK does not implement WND_PROP_VISIBLE.
                    visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_AUTOSIZE)
                if visible <= 0:
                    break
            except cv2.error:
                break
            stop.wait(.03)
    except Exception as exc:
        errors.put(f"双相机录制：{exc}")
    finally:
        stop.set()
        for thread in threads:
            if thread.ident is not None:
                thread.join()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if not args.no_preview:
            cv2.destroyAllWindows()
    for camera in cameras:
        camera.verify()
    messages = []
    while True:
        try:
            messages.append(errors.get_nowait())
        except Empty:
            break
    metadata = {
        "mode": "demo" if args.demo else "live",
        "capture_ok": not messages,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "width": args.width, "height": args.height, "nominal_fps": args.fps,
        "timestamp": "host monotonic receipt and SDK timestamps; no hardware synchronization",
        "cameras": {camera.label: {"serial": camera.serial, "name": camera.name, "frames": camera.count,
                                  "video": camera.path.name, "index": camera.path.with_suffix(".csv").name,
                                  "calibration": camera.calibration.name if camera.calibration.is_file() else None}
                    for camera in cameras},
        "errors": messages,
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    for camera in cameras:
        print(f"相机 {camera.label} ({camera.serial})：{camera.count} 帧")
    for message in messages:
        print(message, file=sys.stderr)
    return int(bool(messages))


def main():
    parser = argparse.ArgumentParser(description="同时录制两台大白的彩色视频")
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--list", action="store_true", help="列出识别到的相机与序列号")
    commands.add_argument("--demo", action="store_true", help="用两路模拟画面验证录制")
    parser.add_argument("--serials", nargs=2, metavar=("A", "B"), help="按顺序指定相机 A、B 的序列号")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="输出根目录")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--duration", type=float, help="录制秒数")
    parser.add_argument("--no-preview", action="store_true", help="在无桌面环境运行")
    parser.add_argument("--no-shoulders", action="store_true", help="只显示彩色预览，关闭双肩识别")
    parser.add_argument("--shoulder-python", default=str(Path.home() / "anaconda3/envs/Robot_env/bin/python"),
                        help="RTMPose 推理解释器")
    args = parser.parse_args()
    if min(args.width, args.height, args.fps) <= 0:
        parser.error("宽、高和帧率必须大于 0")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration 必须为正的有限秒数")
    if args.serials and (args.demo or args.list or len(set(args.serials)) != 2):
        parser.error("--serials 需要两个不同的序列号，仅用于实体录制")
    try:
        if args.demo:
            return save_session(args, [(f"DEMO-{a}", "Synthetic", None) for a in ("A", "B")], None)
        sdk, context, found = discover()
        if args.list:
            for serial, (name, _) in sorted(found.items()):
                print(f"{serial}  {name}")
            return 0
        serials = args.serials
        if serials is None:
            serials = sorted(serial for serial, (name, _) in found.items() if "dabai" in name.casefold())
            if len(serials) != 2:
                raise ValueError("需要检测到两台大白。用 --list 查看设备，用 --serials A B 指定两台相机")
        missing = [serial for serial in serials if serial not in found]
        if missing:
            raise ValueError(f"未找到序列号 {', '.join(missing)}，用 --list 查看设备")
        return save_session(args, [(serial, *found[serial]) for serial in serials], sdk)
    except (RuntimeError, ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
