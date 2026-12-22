"""Run one verified MediaPipe mannequin plan in a fresh Python interpreter."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

import numpy as np

_WORKER = Path(__file__).resolve()
_ROOT = _WORKER.parents[1]
_FRAME_FIELDS = ("normal_base", "R_base_task", "shoulders_base_m",
                 "finger_normals_base", "finger_weights")


def _supervise(session):
    # Limit BLAS before Python imports NumPy. No Jupyter, viewer or camera
    # threads in the worker. A slow notebook cannot fill an output pipe.
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    output = session / "console.txt"
    with output.open("wb") as sink, output.open("rb") as source:
        proc = subprocess.Popen([sys.executable, "-u", str(_WORKER), str(session)],
                                cwd=_ROOT, env=env, start_new_session=True,
                                stdin=subprocess.PIPE, stdout=sink, stderr=subprocess.STDOUT)
        interrupted = False
        try:
            proc.stdin.write(b"1")
            proc.stdin.flush()
            while True:
                # Popen.wait delays KeyboardInterrupt to let a foreground
                # child receive SIGINT. Our isolated session relies on EOF.
                code = proc.poll()
                chunk = source.read()
                if chunk:
                    print(chunk.decode("utf-8", errors="replace"), end="", flush=True)
                if code is not None:
                    break
                time.sleep(.05)
        except KeyboardInterrupt:
            interrupted = True
        finally:
            # EOF cancels the next dispatch, even if the kernel disappears.
            # Never terminate the worker during end_servo or device cleanup.
            proc.stdin.close()
            while proc.returncode is None:
                try:
                    proc.wait()
                except KeyboardInterrupt:
                    continue
        if interrupted:
            # A stop or disconnect failure must survive the notebook interrupt.
            print(source.read().decode("utf-8", errors="replace"), end="", flush=True)
        return proc.returncode, interrupted


def _report(session):
    from scripts.compliant_timing import timing_report

    receipt = session / "run_dir"
    if not receipt.exists():
        return None
    run = Path(receipt.read_text(encoding="utf-8"))
    path = run / "compliant_run.npz"
    if not path.is_file():
        return None
    print("本次计时日志", path)
    with np.load(path, allow_pickle=False) as log:
        print(timing_report(log))
        if str(log["status"]) == "completed":
            return run
    return None


def execute_in_process(plan_path, gravity_cal_path, surface_frame, robot_config, compliant_cfg, *, digests):
    """Launch once after notebook checks. Return only this worker's completed run."""
    if not surface_frame.get("used_cloud") or surface_frame.get("palmar") or "dual_budget_n" in surface_frame:
        raise ValueError("独立进程仅用于点云定位的 MediaPipe 腕部导纳计划")
    request = dict(parent=os.getpid(), plan=str(Path(plan_path).resolve()),
                   calibration=str(Path(gravity_cal_path).resolve()),
                   digests={str(Path(p).resolve()): sha for p, sha in digests.items()},
                   frame={k: np.asarray(surface_frame[k], float).tolist() for k in _FRAME_FIELDS},
                   robot=robot_config, cfg=asdict(compliant_cfg))
    with TemporaryDirectory(prefix="rm65-control-") as tmp:
        session = Path(tmp)
        (session / "request.json").write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        try:
            code, interrupted = _supervise(session)
        finally:
            # Summarize only after shutdown, including a rejected last tick.
            try:
                run = _report(session)
            except Exception as exc:
                print(f"计时日志读取失败，{exc}")
                run = None
        if code:
            error = session / "error"
            reason = error.read_text(encoding="utf-8") if error.is_file() else f"退出码 {code}"
            if not interrupted or not reason.startswith("KeyboardInterrupt:"):
                raise RuntimeError(f"独立控制进程异常结束，{reason}")
        if interrupted:
            raise KeyboardInterrupt("已中断，独立控制进程已退出")
        if run is None:
            raise RuntimeError("未收到本次控制进程的完整日志，请核对设备状态")
        return run


def _cpu_times():
    """Linux per-CPU total/idle ticks. Guest time is already in user time."""
    result = {}
    try:
        with open("/proc/stat", encoding="ascii") as stats:
            for line in stats:
                if not line.startswith("cpu"):
                    break
                cpu, *ticks = line.split()
                if cpu[3:].isdigit() and len(ticks) >= 4:
                    result[int(cpu[3:])] = (sum(map(int, ticks[:8])), int(ticks[3]))
    except (OSError, ValueError):
        return {}
    return result


def _choose_cpu(allowed, busy, siblings):
    # Avoid pinning on a busy CPU or fighting its SMT sibling. A single
    # physical core is better left to the scheduler, as is a short sample.
    if len({siblings[c] for c in allowed if c in siblings}) < 2:
        return None
    peak = {}
    for cpu, group in siblings.items():
        peak[group] = max(peak.get(group, 0.), busy.get(cpu, 1.))
    candidates = [c for c in allowed if c in siblings and peak[siblings[c]] < .5]
    return min(candidates, key=lambda c: (peak[siblings[c]], busy[c], c == 0, c), default=None)


def _idle_cpu(before):
    if not before:
        return None
    allowed = os.sched_getaffinity(0)
    busy, siblings = {}, {}
    for cpu, (total, idle) in _cpu_times().items():
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        siblings[cpu] = path.read_text(encoding="ascii").strip()
        if cpu in before:
            elapsed = total - before[cpu][0]
            if elapsed >= 10:
                busy[cpu] = 1. - (idle - before[cpu][1]) / elapsed
    return _choose_cpu(allowed, busy, siblings)


def _configure_servo(before):
    """One-shot worker only. Called after the sensor and hand threads start."""
    # Limit possible GIL waits without changing the notebook interpreter.
    if sys.getswitchinterval() > .001:
        sys.setswitchinterval(.001)
    affinity, nice = "未绑定（无空闲核心或采样不足）", "不可用"
    if sys.platform.startswith("linux"):
        try:
            cpu = _idle_cpu(before)
            if cpu is not None:
                os.sched_setaffinity(0, {cpu})
                affinity = str(cpu)
        except OSError as exc:
            affinity = f"未绑定（{type(exc).__name__}）"
        # Keep normal time sharing. Never require elevated privileges or
        # promote the servo above kernel/device threads with SCHED_FIFO.
        try:
            nice = os.getpriority(os.PRIO_PROCESS, 0)
            if nice > -5:
                os.setpriority(os.PRIO_PROCESS, 0, -5)
                nice = os.getpriority(os.PRIO_PROCESS, 0)
        except PermissionError:
            nice = f"{nice}（权限不足，沿用系统优先级）"
        except OSError as exc:
            nice = f"{nice}（保留原优先级，{type(exc).__name__}）"
    return f"控制线程 CPU={affinity}，nice={nice}，Python 切换间隔 {sys.getswitchinterval()*1000:g} ms"


def main():
    """Worker entry. A one-byte start followed by an open pipe binds it to the kernel."""
    session = Path(sys.argv[1])
    if os.read(0, 1) != b"1":
        raise RuntimeError("未收到启动请求")
    request = json.loads((session / "request.json").read_text(encoding="utf-8"))
    parent = request["parent"]
    cancelled = False

    def cancel(*_):
        nonlocal cancelled
        cancelled = True

    def check_cancel():
        if cancelled or os.getppid() != parent or select.select((0,), (), (), 0)[0]:
            raise KeyboardInterrupt("Notebook 已中断或退出，停止执行")

    signal.signal(signal.SIGINT, cancel)
    signal.signal(signal.SIGTERM, cancel)
    check_cancel()
    cpu_before = _cpu_times()
    sys.path.insert(0, str(_ROOT))
    from scripts import compliant_massage as cm

    plan, cal = Path(request["plan"]), Path(request["calibration"])
    hashes = request["digests"]
    if not {str(plan), str(cal)} <= hashes.keys() or any(
            cm.bench.digest(path) != expected for path, expected in hashes.items()):
        raise RuntimeError("预演文件已变化，取消实机执行")
    with np.load(plan, allow_pickle=False) as saved:
        if (not bool(saved["live_start"]) or bool(saved["palmar"]) or "thumb_target_m" not in saved
                or json.loads(str(saved["config"])) != request["robot"]):
            raise RuntimeError("需要当前设备对应的现场拇指预演计划")
    frame = {k: np.asarray(request["frame"][k], float) for k in _FRAME_FIELDS}
    frame["used_cloud"] = True
    cfg = cm.CompliantConfig(**request["cfg"])
    check_cancel()
    print(f"独立控制进程 PID {os.getpid()}，高跟随间隔上限 10 ms", flush=True)
    cm.execute_compliant(
        plan, cal, frame, request["robot"], cfg,
        stages="all", pause_at_hover=False, record_sleeves=False, phase_activation=None,
        check_cancel=check_cancel, configure_servo=lambda: _configure_servo(cpu_before),
        on_run_dir=lambda path: (session / "run_dir").write_text(str(path), encoding="utf-8"),
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("请从 MediaPipe Notebook 实机按揉单元格启动")
    try:
        main()
    except BaseException as exc:
        (Path(sys.argv[1]) / "error").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        raise
