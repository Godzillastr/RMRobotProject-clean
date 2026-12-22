"""Offline diagnostics for the timestamps in compliant_run.npz."""

import numpy as np


def timing_report(log):
    """Summarize wall-clock intervals and CPU time on the control thread."""
    stages = np.asarray(log.get("tick_stage", []))
    unavailable = "暂无可用的分段计时记录。"
    if stages.ndim != 1 or not stages.size:
        return unavailable

    # Read each NPZ column only once. Missing checkpoints are common in the
    # last tick of an aborted run, and older logs have fewer timestamps.
    t = {}
    for key in log:
        if key.endswith("_s"):
            column = np.asarray(log[key])
            if column.shape == stages.shape and column.dtype.kind in "fiu":
                t[key[:-2]] = column

    summary, last = [], []

    def record(label, seconds):
        ms = seconds * 1000
        valid = ms[np.isfinite(ms)]
        if valid.size:
            end = f"{ms[-1]:.3f}" if np.isfinite(ms[-1]) else "—"
            summary.append(f"{label} {end}/{np.percentile(valid, 99):.3f}/{valid.max():.3f}")

    # The arm is stopped for feedback between thumb-first stages. Only
    # consecutive marks in the same stage are comparable to the 10 ms guard.
    same = stages[1:] == stages[:-1]
    if "send_mark" in t and same.size:
        marks = t["send_mark"]
        record("发送间隔", np.where(same, np.diff(marks), np.nan))
        if same[-1] and np.isfinite(marks[-2]):
            for key, name in (("send_mark", "发送标记"), ("deadline_check", "二次检查"),
                              ("first_check", "首次检查")):
                if key in t and np.isfinite(t[key][-1]):
                    last.append(f"上次发送至本帧{name} {(t[key][-1] - marks[-2])*1000:.3f} ms")
                    break
            if "sdk_start" in t and "sdk_end" in t:
                previous = t["sdk_end"][-2] - t["sdk_start"][-2]
                if np.isfinite(previous):
                    last.append(f"上一帧 SDK {previous*1000:.3f} ms")

    for label, start, stop in (
        ("位姿预测", "prep_start", "wait_start"),
        ("唤醒偏差", "scheduled", "wake"),
        ("力处理", "wake", "force_ready"),
        ("读取缓存", "read_start", "read_end"),
        ("重力补偿", "read_end", "compensate_end"),
        ("限幅滤波", "compensate_end", "force_ready"),
        ("导纳段", "force_ready", "admittance_ready"),
        ("导纳更新", "admittance_start", "admittance_ready"),
        ("关节计算", "admittance_ready", "joint_ready"),
        ("关节检查", "joint_ready", "servo_call"),
        ("关节段", "admittance_ready", "servo_call"),
        ("目标校验", "servo_begin", "first_check"),
        ("状态校验", "first_check", "ready_end"),
        ("SDK", "sdk_start", "sdk_end"),
        ("驱动调用", "servo_call", "servo_exit" if "servo_exit" in t else "servo_return"),
        ("帧末收尾", "servo_return", "cycle_end"),
    ):
        if start in t and stop in t:
            record(label, t[stop] - t[start])

    # Compare CPU and elapsed time over matching endpoints only. Their
    # difference alone cannot distinguish waiting for I/O from preemption.
    longest = 0.
    for label, start, end in (
        ("唤醒至驱动退出", "wake", "servo_exit"),
        ("唤醒至读完缓存", "wake", "read_end"),
        ("补偿与滤波段", "read_end", "force_ready"),
        ("导纳段", "force_ready", "admittance_ready"),
        ("关节段", "admittance_ready", "servo_call"),
        ("驱动调用", "servo_call", "servo_exit"),
    ):
        if not {start, end, start + "_cpu", end + "_cpu"} <= t.keys():
            continue
        wall = (t[end][-1] - t[start][-1]) * 1000
        cpu = (t[end + "_cpu"][-1] - t[start + "_cpu"][-1]) * 1000
        if np.isfinite(wall) and np.isfinite(cpu):
            detail = f"{label}，墙钟 {wall:.3f} ms，线程 CPU {cpu:.3f} ms"
            if start == "wake" and end == "servo_exit":
                last.append(detail)
            elif wall > longest:
                longest, slowest = wall, detail
    if longest:
        last.append(f"末帧耗时最长的已计时区段为{slowest}")

    if not summary and not last:
        return unavailable
    lines = [f"末帧索引 {stages.size-1} · {stages[-1]}", *last]
    if summary:
        lines.append("分段计时（ms，末帧/P99/峰值，— 表示没有记录）")
        lines.extend("  |  ".join(summary[i:i+3]) for i in range(0, len(summary), 3))
    return "\n".join(lines)
