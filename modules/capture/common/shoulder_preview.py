"""Background RGB-D shoulder localization for the live camera preview."""
import json
from pathlib import Path
from queue import Empty, Full, Queue
import struct
import subprocess
import sys
from threading import Thread
import time

import cv2
import numpy as np


class ShoulderPreview:
    def __init__(self, python, calibration_path=Path("camera_calibration.json")):
        self.process = subprocess.Popen(
            [python, "-B", str(Path(__file__).resolve()), str(calibration_path.resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        self.frames = Queue(maxsize=1)
        self.result = None
        self.failed = False
        self.thread = Thread(target=self.infer, daemon=True)
        self.thread.start()

    def infer(self):
        try:
            with self.process.stdin as request, self.process.stdout as response:
                while (item := self.frames.get()) is not None:
                    stamp, image, depth, scale = item
                    ok, encoded = cv2.imencode(".jpg", image)
                    if not ok:
                        raise RuntimeError("无法编码实时 RGB 帧")
                    raw = depth.tobytes() if depth is not None else b""
                    request.write(struct.pack("<IId", encoded.size, len(raw), scale))
                    request.write(encoded.tobytes())
                    request.write(raw)
                    request.flush()
                    reply = response.readline()
                    if not reply:
                        raise RuntimeError("肩部识别进程已退出")
                    self.result = stamp, image, json.loads(reply)
        except Exception as exc:
            self.failed = True
            print(f"肩部预览不可用：{exc}", file=sys.stderr, flush=True)

    def submit(self, image, depth=None, scale=0.0):
        # The camera thread always keeps the newest unsent image.
        try:
            self.frames.get_nowait()
        except Empty:
            pass
        self.frames.put_nowait((time.monotonic(), image, None if depth is None else depth.copy(), scale))

    def draw(self, image):
        result = self.result  # One immutable snapshot of the worker response.
        vis = image.copy()
        if self.failed:
            label = "Shoulder tracking unavailable"
        elif result is None or time.monotonic() - result[0] > 0.35:
            label = "Detecting shoulders..."
        elif not result[2]["shoulders"]:
            label = "Shoulders not detected"
        else:
            # Overlay the analyzed source frame so motion cannot shift the markers.
            vis = result[1].copy()
            data = result[2]
            points = [tuple(row[:2]) for row in data["shoulders"]]
            cv2.line(vis, *points, (25, 25, 25), 7, cv2.LINE_AA)
            cv2.line(vis, *points, (40, 224, 255), 3, cv2.LINE_AA)
            for side, point, (_, _, score) in zip(("L", "R"), points, data["shoulders"]):
                cv2.circle(vis, point, 7, (25, 25, 25), -1, cv2.LINE_AA)
                cv2.circle(vis, point, 5, (40, 224, 255), -1, cv2.LINE_AA)
                _label(vis, f"{side} {score:.2f}", (point[0] + 8, point[1] - 8))
            if data["xyz_mm"]:
                for side, xyz, y in zip(("L", "R"), data["xyz_mm"], (25, 48)):
                    x, dy, z = xyz
                    _label(vis, f"{side} XYZ  {x:.0f}, {dy:.0f}, {z:.0f} mm", (12, y))
                for a, b in data["normals_uv"]:
                    cv2.circle(vis, tuple(a), 4, (70, 235, 80), -1, cv2.LINE_AA)
                    cv2.arrowedLine(vis, tuple(a), tuple(b), (70, 235, 80), 3,
                                    cv2.LINE_AA, tipLength=.22)
                label = "Local PCA normals" if data["normals_uv"] else "Surface normal unavailable"
                _label(vis, label, (12, 71))
            else:
                _label(vis, "RGB only - no valid shoulder depth", (12, 26))
            return vis
        _label(vis, label, (12, 26))
        return vis

    def close(self):
        try:
            self.frames.get_nowait()
        except Empty:
            pass
        try:
            self.frames.put_nowait(None)
        except Full:
            pass
        # A stalled inference must not hold up finishing the recording.
        self.thread.join(timeout=0.5)
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.thread.join(timeout=0.5)


def _label(image, text, anchor):
    cv2.putText(image, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, .5,
                (25, 25, 25), 3, cv2.LINE_AA)
    cv2.putText(image, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, .5,
                (40, 224, 255), 1, cv2.LINE_AA)


class DepthGeometry:
    """Lift RGB shoulder pixels into the color camera frame."""

    def __init__(self, calibration):
        self.shape = tuple(calibration["depth_intr"][k] for k in ("height", "width"))
        self.color_shape = tuple(calibration["color_intr"][k] for k in ("height", "width"))
        self.K, self.D = self.optics(calibration, "color")
        kd, dd = self.optics(calibration, "depth")
        self.transform = np.asarray(calibration["T_color_depth"])
        y, x = np.indices(self.shape)
        uv = np.column_stack((x.ravel(), y.ravel())).astype(float)
        xy = cv2.undistortPoints(uv[:, None], kd, dd).reshape(-1, 2)
        self.rays = np.column_stack((xy, np.ones(len(xy)))) @ self.transform[:3, :3].T

    @staticmethod
    def optics(calibration, name):
        intr = calibration[name + "_intr"]
        dist = calibration[name + "_dist"]
        return (np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1.]]),
                np.array([dist[k] for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")]))

    def project(self, points):
        return cv2.projectPoints(points, np.zeros(3), np.zeros(3), self.K, self.D)[0].reshape(-1, 2)

    def register(self, depth, scale):
        z = depth.ravel() * (scale / 1000.)
        valid = z > 0
        points = self.rays[valid] * z[valid, None] + self.transform[:3, 3]
        aligned = np.full(self.color_shape, np.inf)
        points = points[points[:, 2] > 0]
        if len(points):
            uv = np.rint(self.project(points)).astype(int)
            h, w = self.color_shape
            inside = (uv >= 0).all(axis=1) & (uv < [w, h]).all(axis=1)
            np.minimum.at(aligned, (uv[inside, 1], uv[inside, 0]), points[inside, 2])
        return points, aligned

    def lift(self, uv, aligned):
        pixels = np.rint(uv).astype(int)
        h, w = aligned.shape
        if (pixels < 3).any() or (pixels >= [w - 3, h - 3]).any():
            return None
        depths = []
        for x, y in pixels:
            patch = aligned[y - 3:y + 4, x - 3:x + 4]
            valid = patch[np.isfinite(patch)]
            if len(valid) < 12:
                return None
            if np.diff(np.percentile(valid, (10, 90)))[0] > .06:
                return None
            depths.append(np.median(valid))
        xy = cv2.undistortPoints(uv[:, None], self.K, self.D).reshape(-1, 2)
        xyz = np.column_stack((xy, np.ones(2))) * np.asarray(depths)[:, None]
        if not .18 < np.linalg.norm(xyz[1] - xyz[0]) < .46:
            return None
        return xyz

    def normal_arrow(self, points, center):
        # Preview uses the visible shoulder surface and camera-facing sign.
        local = points[np.linalg.norm(points - center, axis=1) <= .05]
        if len(local) < 30:
            return None
        d = np.linalg.norm(local - np.median(local, axis=0), axis=1)
        local = local[d <= np.percentile(d, 90)]
        surface = local.mean(axis=0)
        q = local - surface
        values, axes = np.linalg.eigh(q.T @ q)
        if values[1] < 1e-8 or values[0] / values.sum() > .15:
            return None
        normal = axes[:, 0]
        if normal @ surface > 0:
            normal = -normal
        return np.rint(self.project(np.stack([surface, surface + .05 * normal]))).astype(int).tolist()


def subject_crop(depth):
    """Find a stable-size torso crop from registered foreground depth."""
    h, w = depth.shape
    center = depth[h // 4:3 * h // 4, w // 6:5 * w // 6]
    valid = center[np.isfinite(center) & (center > .25) & (center < 1.2)]
    if len(valid) < 500:
        return None
    anchor = np.percentile(valid, 35)
    mask = np.zeros(depth.shape, np.uint8)
    mask[:, w // 12:11 * w // 12] = (np.abs(depth[:, w // 12:11 * w // 12] - anchor) < .18)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, boxes, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    x, y, bw, bh, count = boxes[1 + boxes[1:, 4].argmax()]
    if count < 5000:
        return None
    return x - .15 * bw, y - .12 * bh, bw * 1.3, bh * 1.24


def locate_frame(net, detector, make_crop, image, geometry, depth, scale):
    h, w = image.shape[:2]
    points = aligned = roi = None
    if geometry is not None and depth is not None and geometry.color_shape == (h, w):
        points, aligned = geometry.register(depth, scale)
        roi = subject_crop(aligned)
    estimates = {}
    result = {"shoulders": [], "xyz_mm": [], "normals_uv": []}
    for crop in (roi, None) if roi is not None else (None,):
        sh = detector(net, image, *make_crop(w, h, roi=crop))[5:7]
        uv = sh[:, :2]
        margin = .02 * np.array([w, h])
        if (not np.isfinite(sh).all() or (sh[:, 2] < .35).any() or (uv < margin).any()
                or (uv >= [w, h] - margin).any() or np.linalg.norm(uv[0] - uv[1]) < .08 * w):
            continue
        scores = float(sh[:, 2].min())
        xyz = geometry.lift(uv, aligned) if aligned is not None else None
        rank = xyz is not None, scores
        if not estimates or rank > estimates["rank"]:
            estimates = {"rank": rank, "sh": sh, "xyz": xyz}
        if xyz is not None:
            break
    if estimates:
        result["shoulders"] = [[round(x), round(y), score] for x, y, score in estimates["sh"].tolist()]
        if (xyz := estimates["xyz"]) is not None:
            result["xyz_mm"] = (xyz * 1000).tolist()
            for center in xyz:
                arrow = geometry.normal_arrow(points, center)
                if arrow is not None:
                    result["normals_uv"].append(arrow)
    return result


def serve(calibration_path):
    """Run the repository's model in the Python environment with newer OpenCV."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from scripts.detect_shoulder_skeleton import DEFAULT_MODEL, detect_pose, make_crop_params

    cv2.setNumThreads(2)
    net = cv2.dnn.readNetFromONNX(str(DEFAULT_MODEL))
    geometry = None
    request = sys.stdin.buffer
    header_size = struct.calcsize("<IId")
    while header := request.read(header_size):
        size, depth_size, scale = struct.unpack("<IId", header)
        image = cv2.imdecode(np.frombuffer(request.read(size), np.uint8), cv2.IMREAD_COLOR)
        depth_bytes = request.read(depth_size)
        depth = None
        if depth_size:
            if geometry is None:
                geometry = DepthGeometry(json.loads(calibration_path.read_text()))
            depth = np.frombuffer(depth_bytes, "<u2").reshape(geometry.shape)
        result = locate_frame(net, detect_pose, make_crop_params, image, geometry, depth, scale)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    serve(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("camera_calibration.json"))
