"""Inspection plots for this recording, separate from robot control."""

from pathlib import Path
from contextlib import ExitStack
import subprocess
import numpy as np
import cv2


def video(session, tracks, output):
    """Export paired crops. Do not draw occluded fingers or bridge tracking gaps."""
    ids = np.flatnonzero(tracks["analysis_window"])
    t = tracks["time_s"][ids]
    fps = (len(t) - 1) / (t[-1] - t[0])
    temp = Path(output).with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1200x460",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with ExitStack() as stack:
        caps = {k: cv2.VideoCapture(str(session / f"camera_{k}.avi")) for k in "AB"}
        for cap in caps.values():
            stack.callback(cap.release)
        encoder = stack.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE))
        for i in ids:
            frame = np.full((460, 1200, 3), (42, 30, 19), np.uint8)
            for k, x, y, left, color in [
                ("A", 256, 218, 0, (180, 238, 56)),
                ("B", 230, 56, 600, (80, 188, 255)),
            ]:
                cap = caps[k]
                num = int(tracks[k + "_frame"][i])
                if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != num:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, num)
                ok, im = cap.read()
                if not ok:
                    raise ValueError(f"无法解码相机 {k} 第 {num} 帧")
                pic = cv2.resize(
                    im[y : y + 134, x : x + 200],
                    (600, 402),
                    interpolation=cv2.INTER_CUBIC,
                )
                shoulder = tracks[k + "_shoulders_smooth_px"][i, 1]
                hand = tracks[k + "_hand_smooth_px"][i]
                label = "A   BACK  /  THUMB" if k == "A" else "B   FRONT  /  FINGERS"
                if np.isfinite(shoulder).all():
                    center = np.rint((shoulder - [x, y]) * 3 + 1).astype(int)
                    for col, w in [((38, 25, 13), 6), ((255, 255, 255), 2)]:
                        cv2.circle(pic, center, 13, col, w, cv2.LINE_AA)
                        cv2.drawMarker(
                            pic, center, col, cv2.MARKER_CROSS, 36, w, cv2.LINE_AA
                        )
                if np.isfinite(hand).all():
                    p = np.rint((hand - [x, y]) * 3 + 1).astype(np.int32)
                    chains = (
                        [[0, 1, 2, 3, 4]]
                        if k == "A"
                        else [[0, 5, 9, 13, 17, 0]]
                        + [list(range(j, j + 4)) for j in range(5, 21, 4)]
                    )
                    for col, w in [((38, 25, 13), 5), (color, 2)]:
                        for path in chains:
                            cv2.polylines(pic, [p[path]], False, col, w, cv2.LINE_AA)
                        for j in set(sum(chains, [])):
                            cv2.circle(pic, p[j], w + 1, col, -1, cv2.LINE_AA)
                else:
                    label += "   /   LOST"
                frame[58:, left : left + 600] = pic
                cv2.putText(
                    frame, label, (left + 18, 38), 0, 0.72, color, 2, cv2.LINE_AA
                )
            cv2.putText(
                frame,
                f"{tracks['time_s'][i]:05.2f} s",
                (465, 38),
                0,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"{tracks['B_minus_A_ms'][i]:+.1f} ms",
                (1055, 38),
                0,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            encoder.stdin.write(frame.tobytes())
    if encoder.returncode:
        raise RuntimeError("ffmpeg 编码失败")
    temp.replace(output)


def comparison(data):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 5), layout="constrained")
    ax = fig.add_subplot(121, projection="3d")
    trace = fig.add_subplot(122)
    for key, label, color in [
        ("points_shoulder_m", "示教估计", "#137a7a"),
        ("gaia_shoulder_m", "GaiaHand", "#d05a23"),
    ]:
        hand = data[key] * 1000
        for j in range(1, 21, 4):
            path = [0, *range(j, j + 4)]
            ax.plot(
                *hand[0, path].T,
                "o-",
                ms=3,
                color=color,
                label=label if j == 1 else None,
            )
            ax.plot(*hand[:, j + 3].T, color=color, alpha=0.65)
        z = hand[:, 4, 2]
        trace.plot(data["phase"], z - z.mean(), color=color, lw=2, label=label)
    ax.scatter(0, 0, 0, marker="+", color="black", s=100, label="假人右肩")
    ax.set(
        xlabel="X (mm)",
        ylabel="Y (mm)",
        zlabel="Z (mm)",
        title="肩部系 · 首帧手型及五指尖轨迹",
    )
    ax.set_box_aspect(
        [np.ptp(lim) for lim in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim())]
    )
    ax.legend(loc="upper left")
    trace.set(xlabel="周期相位", ylabel="相对均值 (mm)", title="拇指尖 Z 方向运动")
    trace.grid(alpha=0.2)
    trace.legend()
    plt.show()
