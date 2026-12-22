"""Coordinate the Orbbec worker and build a streaming, video-indexed join."""
import asyncio
from contextlib import nullcontext
import csv
import json
import logging
from pathlib import Path
import subprocess
import time


LOG = logging.getLogger("capture")


def start_camera(args, directory):
    command = [args.rgbd_python, "-s", str(Path(__file__).with_name("dabai.py").resolve())]
    if args.demo:
        command.append("--demo")
    if args.live_tactile and not args.no_rgbd_preview:
        command.append("--preview")
        if getattr(args, "video_tactile", False) and not args.no_shoulder_overlay:
            command.extend(("--shoulder-python", str(Path(args.shoulder_python).expanduser().absolute()),
                            "--shoulder-max-delta-ms", str(args.max_delta_ms)))
    with (directory / "camera.log").open("xb") as log:
        return subprocess.Popen(command, cwd=directory, stdin=subprocess.PIPE,
                                stdout=log, stderr=log, start_new_session=True)


async def watch_camera(process, directory, stop):
    path = directory / "camera.csv"
    last = time.monotonic()
    size = 0
    while process.poll() is None:
        await asyncio.sleep(.25)
        if path.exists() and path.stat().st_size > size:
            size = path.stat().st_size
            last = time.monotonic()
        if time.monotonic() - last > 15:
            raise RuntimeError("相机无响应，请检查 camera.log")
    stop.set()


def stop_camera(process):
    try:
        code = process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        raise RuntimeError("相机关闭超时，请检查 camera.log")
    if code:
        raise RuntimeError(f"相机进程退出码 {code}，请检查 camera.log")


class Nearest:
    """Two adjacent samples suffice for increasing queries on a sorted stream."""
    def __init__(self, samples):
        self.samples = iter(samples)
        self.before = None
        self.after = next(self.samples, None)

    def match(self, target, window):
        while self.after and self.after[0] < target:
            self.before, self.after = self.after, next(self.samples, None)
        best = min(filter(None, (self.before, self.after)), key=lambda x: abs(x[0] - target), default=None)
        if best and abs(best[0] - target) <= window:
            return best[1], (best[0] - target) / 1e6
        return None, None


def samples(stream):
    for line in stream:
        sample = json.loads(line)
        yield sample["received_monotonic_ns"], sample


def camera_samples(stream, kind):
    previous = -1
    for row in csv.DictReader(stream):
        if row["kind"] != kind:
            continue
        stamp = int(row["monotonic_ns"])
        if stamp < previous:
            raise ValueError(f"{kind} 相机时间回退，请检查 camera.csv")
        previous = stamp
        yield stamp, row


def tracked_body(data, name):
    bodies = [b for b in data.get("rigid_bodies", []) if b["name"] == name]
    return bodies[0] if len(bodies) == 1 and bodies[0]["is_tracked"] else {}


def synchronize_video_tactile(directory, max_delta_ms):
    window = round(max_delta_ms * 1e6)
    counts = dict(color=0, glove_matched=0, depth_matched=0, complete=0)
    left_path = directory / "glove_left_raw.jsonl"
    with_left = left_path.is_file()
    if with_left:
        counts["glove_left_matched"] = 0
    with ((directory / "camera.csv").open() as camera,
          (directory / "camera.csv").open() as depth_stream,
          (directory / "glove_raw.jsonl").open() as gloves,
          (left_path.open() if with_left else nullcontext(())) as left_samples,
          (directory / "video_tactile_sync.csv").open("x", newline="") as output):
        glove = Nearest(samples(gloves))
        left = Nearest(samples(left_samples))
        depths = Nearest(camera_samples(depth_stream, "depth"))
        rows = csv.writer(output)
        columns = ["color_index", "color_monotonic_ns", "glove_sequence", "glove_delta_ms",
                   *(f"adc_{i:02}" for i in range(1, 46)),
                   "depth_path", "scale_mm", "depth_delta_ms"]
        if with_left:
            columns.extend(["glove_left_sequence", "glove_left_delta_ms",
                            *(f"left_adc_{i:02}" for i in range(1, 46))])
        rows.writerow(columns)
        for stamp, frame in camera_samples(camera, "color"):
            sample, delta = glove.match(stamp, window)
            depth, depth_delta = depths.match(stamp, window)
            row = [frame["index"], stamp, sample["sequence"] if sample else None, delta,
                   *(sample["data"]["adc"] if sample else [None] * 45),
                   f"depth/{int(depth['index']):08d}.png" if depth else None,
                   depth["scale_mm"] if depth else None, depth_delta]
            left_matched = True
            if with_left:
                left_sample, left_delta = left.match(stamp, window)
                left_matched = left_sample is not None
                counts["glove_left_matched"] += left_matched
                row.extend([left_sample["sequence"] if left_matched else None, left_delta,
                            *(left_sample["data"]["adc"] if left_matched else [None] * 45)])
            rows.writerow(row)
            counts["color"] += 1
            counts["glove_matched"] += sample is not None
            counts["depth_matched"] += depth is not None
            counts["complete"] += sample is not None and depth is not None and left_matched
    LOG.info("彩色、深度与触觉同步统计 %s", counts)
    return counts


def synchronize(directory, args):
    window = round(args.max_delta_ms * 1e6)
    counts = dict(color=0, depth_matched=0, glove_matched=0, mocap_matched=0,
                  rigid_tracked=0, skeleton=0, complete=0)
    pose = "x y z qx qy qz qw".split()
    with_arm = getattr(args, "record_arm", False)
    arm_path = directory / "arm_raw.jsonl"
    arm_columns = []
    if with_arm:
        counts["arm_matched"] = 0
        arm_columns = ["arm_sequence", "arm_delta_ms", *(f"arm_j{i}_deg" for i in range(1, 7))]
    with ((directory / "camera.csv").open() as camera,
          (arm_path.open() if with_arm and arm_path.exists() else nullcontext(())) as joints,
          (directory / "camera.csv").open() as depth_stream,
          (directory / "glove_raw.jsonl").open() as gloves,
          (directory / "mocap_raw.jsonl").open() as motions,
          (directory / "rgbd_sync.csv").open("x", newline="") as output):
        depths = Nearest(camera_samples(depth_stream, "depth"))
        glove, mocap = Nearest(samples(gloves)), Nearest(samples(motions))
        arm = Nearest(samples(joints))
        rows = csv.writer(output)
        rows.writerow(["color_index", "color_monotonic_ns", "depth_path", "scale_mm", "depth_delta_ms",
                       "glove_sequence", "glove_delta_ms", "mocap_sequence", "mocap_frame_number",
                       "mocap_delta_ms", "skeleton", "rigid_name", "rigid_tracked",
                       *("rigid_" + k for k in pose), "complete", *(f"adc_{i:02}" for i in range(1, 46)),
                       *arm_columns])
        for t, frame in camera_samples(camera, "color"):
            depth, dd = depths.match(t, window)
            g, gd = glove.match(t, window)
            m, md = mocap.match(t, window)
            data = m["data"] if m else {}
            body = tracked_body(data, args.rigid_name)
            skeleton = any(s.get("type") == 1 and s.get("bones") for s in data.get("custom_skeletons", ()))
            complete = bool(depth and g and body and skeleton)
            arm_values = []
            if with_arm:
                a, ad = arm.match(t, window)
                counts["arm_matched"] += a is not None
                complete = complete and a is not None
                arm_values = [a["sequence"], ad, *a["data"]["joint_deg"]] if a else [None] * len(arm_columns)
            rows.writerow([frame["index"], t, f"depth/{int(depth['index']):08}.png" if depth else None,
                           depth["scale_mm"] if depth else None, dd, g["sequence"] if g else None, gd,
                           m["sequence"] if m else None, data.get("frame_number"), md, int(skeleton),
                           args.rigid_name, int(bool(body)), *(body.get(k) for k in pose), int(complete),
                           *(g["data"]["adc"] if g else [None] * 45), *arm_values])
            counts["color"] += 1
            counts["depth_matched"] += depth is not None
            counts["glove_matched"] += g is not None
            counts["mocap_matched"] += m is not None
            counts["rigid_tracked"] += bool(body)
            counts["skeleton"] += skeleton
            counts["complete"] += complete
    LOG.info("RGBD 同步统计 %s", counts)
    return counts
