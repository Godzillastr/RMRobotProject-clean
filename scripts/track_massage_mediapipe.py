"""Offline, specific to the 20261218_191810_270903 camera poses and a right hand.
Run with the pose_detect interpreter. No hardware.
"""

from pathlib import Path
import argparse
import csv
import sys
import numpy as np
import cv2
import mediapipe as mp
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.massage.mediapipe_motion import paired_frames  # noqa: E402
from scripts import detect_shoulder_skeleton as pose  # noqa: E402

# ROIs specific to this take. Shoulder contours in image left-to-right order.
ROIS = {
    "A": ((115, 0, 350, 430), [(151, 235, 97, 90), (390, 239, 55, 47)]),
    "B": ((218, -60, 320, 400), [(256, 130, 51, 97), (431, 137, 77, 108)]),
}
cv2.setNumThreads(1)


def stamps(session, k):
    with (session / f"camera_{k}.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [int(r["video_index"]) for r in rows] != list(range(len(rows))):
        raise ValueError("视频帧编号与 CSV 行号不一致")
    t = np.array([int(r["sdk_system_us"]) for r in rows], dtype=np.int64)
    if not (np.diff(t) > 0).all():
        raise ValueError("Non-monotonic SDK timestamps")
    return t


def contour(gray, ref, box, border=12):
    x, y, w, h = box
    search = gray[y - border : y + h + border, x - border : x + w + border]
    score = cv2.matchTemplate(search, ref[y : y + h, x : x + w], cv2.TM_CCOEFF_NORMED)
    _, peak, _, (u, v) = cv2.minMaxLoc(score)
    if peak < 0.55 or u in (0, 2 * border) or v in (0, 2 * border):
        return np.nan, np.nan, peak

    def parabolic(a, b, c):
        return 0.5 * (a - c) / (a + c - 2 * b + 1e-8)

    dx = parabolic(*score[v, u - 1 : u + 2])
    dy = parabolic(*score[v - 1 : v + 2, u])
    assert abs(dx) <= 0.501 and abs(dy) <= 0.501, "invalid subpixel peak"
    return u - border + dx, v - border + dy, peak


def hand(image, estimator, center, size, angle):
    mat = cv2.getRotationMatrix2D(center, angle, 320 / size)
    mat[:, 2] += 160 - np.array(center)
    crop = cv2.warpAffine(image, mat, (320, 320), borderMode=cv2.BORDER_REPLICATE)
    result = estimator.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    if not result.multi_hand_landmarks:
        return None
    coords = np.array([[a.x, a.y] for a in result.multi_hand_landmarks[0].landmark])
    inv = cv2.invertAffineTransform(mat)
    xy = (coords * 320) @ inv[:, :2].T + inv[:, 2]
    # Model hand-local estimate, axes rotated back from crop to optical axes.
    local = np.array(
        [[a.x, a.y, a.z] for a in result.multi_hand_world_landmarks[0].landmark]
    )
    local[:, :2] = local[:, :2] @ inv[:, :2].T * (320 / size)
    local -= local[0].copy()
    return xy, local


def plausible(k, p):
    # Filter out the cap strap, another hand over the laptop and inverted finger order.
    if k == "A":
        return (
            284 < p[4, 0] < 380
            and 270 < p[4, 1] < 352
            and 350 < p[0, 0] < 490
            and p[0, 0] - p[4, 0] > 42
        )
    return (
        305 < p[12, 0] < 360
        and 113 < p[12, 1] < 180
        and 295 < p[0, 0] < 380
        and p[12, 1] - p[0, 1] > 35
        and p[8, 0] > p[12, 0] > p[16, 0] > p[20, 0]
        and p[8, 0] - p[20, 0] > 13
    )


def extract(session, k, t, net):
    cap = cv2.VideoCapture(str(session / f"camera_{k}.avi"))
    if (
        not cap.isOpened()
        or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(t)
        or (cap.get(3), cap.get(4)) != (640, 360)
    ):
        raise ValueError(f"相机 {k} 视频无法读取、分辨率不匹配或帧数与时间戳不符")
    roi, boxes = ROIS[k]
    affine = pose.make_crop_params(640, 360, roi)
    detections = []
    offsets = []
    points = np.full((len(t), 21, 2), np.nan)
    model = np.full((len(t), 21, 3), np.nan)
    view = np.zeros(len(t), np.int16)
    with mp.solutions.hands.Hands(
        static_image_mode=k == "B",
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.15,
        min_tracking_confidence=0.3,
    ) as detector:
        for i in range(len(t)):
            ok, im = cap.read()
            if not ok:
                raise ValueError(f"bad frame {k}:{i}")
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            if i == 0:
                ref = gray
            if i < 18:
                shoulders = pose.detect_pose(net, im, *affine)[5:7]
                pair = shoulders[np.argsort(shoulders[:, 0])]
                if pair[1, 0] - pair[0, 0] > 145 and pair[:, 2].min() > 0.35:
                    detections.append(pair)
            offsets.append([contour(gray, ref, box) for box in boxes])
            settings = (
                [((360, 280), 400, 90)]
                if k == "A"
                else [
                    ((333, 125), 300, 90),
                    ((333, 125), 315, 180),
                    ((333, 125), 235, 270),
                ]
            )
            for center, sz, ang in settings:
                pred = hand(im, detector, center, sz, ang)
                if pred is not None and plausible(k, pred[0]):
                    points[i], model[i] = pred
                    view[i] = sz
                    break
    cap.release()
    if len(detections) < 5:
        raise ValueError(
            f"not enough unoccluded shoulder detections: {len(detections)}"
        )
    base = np.median(detections, axis=0)
    offsets = np.array(offsets)
    # back view: target is on image right; front view: target is on image left.
    order = [0, 1] if k == "A" else [1, 0]
    shoulders = (base[None, :, :2] + offsets[:, :, :2])[:, order]
    print(
        k,
        "reference",
        len(detections),
        base.round(2),
        "hand hits",
        np.count_nonzero(view),
        "shoulder matches",
        np.isfinite(shoulders).all(axis=(1, 2)).sum(),
        flush=True,
    )
    return dict(
        hand_px=points,
        hand_model_wrist_m=model,
        detected=view > 0,
        crop_size=view,
        shoulders_px=shoulders,
        contour_score=offsets[:, order, 2],
        reference_pose=base[order],
    )


def smooth(arr, sigma=1.3):
    result = arr.copy()
    ids = np.where(np.isfinite(arr.reshape(len(arr), -1)).all(1))[0]
    for run in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
        if len(run) < 4:
            continue
        tmp = median_filter(arr[run], size=(3,) + (1,) * (arr.ndim - 1), mode="nearest")
        result[run] = gaussian_filter1d(tmp, sigma, axis=0, mode="nearest")
    return result


def process(session, output, start, stop):
    ta, tb = stamps(session, "A"), stamps(session, "B")
    ia, ib = paired_frames(ta, tb)
    t = (ta[ia] - ta[0]) * 1e-6
    delta = (tb[ib] - ta[ia]) * 1e-3
    out = dict(
        session=session.name,
        window_frames=[start, stop],
        time_s=t,
        A_frame=ia,
        B_frame=ib,
        B_minus_A_ms=delta,
        A_sdk_system_us=ta[ia],
        B_sdk_system_us=tb[ib],
    )
    net = cv2.dnn.readNetFromONNX(str(pose.DEFAULT_MODEL))
    for k, clock, idx in [("A", ta, ia), ("B", tb, ib)]:
        data = extract(session, k, clock, net)
        for name, item in data.items():
            out[k + "_" + name] = item if name == "reference_pose" else item[idx]
        s = smooth(data["shoulders_px"][idx])
        h = smooth(data["hand_px"][idx])
        out[k + "_shoulders_smooth_px"] = s
        out[k + "_hand_smooth_px"] = h
        rel = h - s[:, 1:2]
        out[k + "_right_shoulder_delta_px"] = rel
        x = s[:, 1] - s[:, 0]
        span = np.linalg.norm(x, axis=1)
        x = x / span[:, None]
        y = np.c_[-x[:, 1], x[:, 0]] * (1 if k == "A" else -1)
        out[k + "_right_shoulder_uv"] = (
            rel @ np.stack([x, y], axis=2) / span[:, None, None]
        )
    # Inspected visually: exclude approach, release, keyboard. These are not force labels.
    keep = (ia >= start) & (ia <= stop)
    out["analysis_window"] = keep
    out["both_valid"] = np.isfinite(out["A_right_shoulder_uv"]).all(
        (1, 2)
    ) & np.isfinite(out["B_right_shoulder_uv"]).all((1, 2))
    ys = out["A_right_shoulder_delta_px"][:, 4, 1]
    if (
        keep.sum() < 20
        or np.any(np.diff(t[keep]) > 0.12)
        or not np.isfinite(ys[keep]).all()
    ):
        raise ValueError("A thumb track interrupted")
    peaks = np.where(keep)[0][find_peaks(ys[keep], distance=16, prominence=2)[0]]
    if len(peaks) < 4:
        raise ValueError("不足三个完整周期，请检查示教窗口或机位")
    out["thumb_peaks_pair_index"] = peaks
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "tracks.npz", **out)
    print("配对数", len(t), "拇指峰值帧", ia[peaks])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--window", type=int, nargs=2, default=(70, 426), metavar=("FIRST", "LAST")
    )
    args = parser.parse_args()
    process(args.session, args.output, *args.window)
