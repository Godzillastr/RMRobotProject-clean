"""Display the capture receiver's latest ADC while its full stream is saved."""
import asyncio
import signal
import threading
import time

from modules.capture.glove.live_view import FingertipArrays


class LiveTactileState:
    """One display sample per glove; the recording queue keeps every sample."""

    def __init__(self):
        self.stop = threading.Event()
        self.done = threading.Event()
        self.error = None
        self._lock = threading.Lock()
        self._latest = {}

    def publish(self, sample):
        with self._lock:
            self._latest[sample.source] = sample

    def take_latest(self, source="glove"):
        with self._lock:
            return self._latest.pop(source, None)


class LiveTactileCapture:
    """Own GUI on the main thread and reception/recording on one worker."""

    def __init__(self, plt, args, recorder):
        self.plt, self.args, self.recorder = plt, args, recorder
        self.state = LiveTactileState()
        self.started = time.perf_counter()
        self.last_receipt = {}
        self.closing_plots = False
        self._interrupted = False
        self._previous_sigint = None
        devices = {"glove": ("主手" if getattr(args, "video_tactile", False) else "", args.name)}
        left_name = getattr(args, "left_address", None) or getattr(args, "left_name", None)
        if left_name:
            devices["glove_left"] = "左手", left_name
        self.plots = {}
        for source, (side, name) in devices.items():
            plot = FingertipArrays(plt, args.vmax, demo=args.demo, device_name=name,
                                   history_seconds=args.history_seconds)
            plot.figure.canvas.manager.set_window_title(f"{side}触觉实时采集 · {name}")
            plot.figure.texts[0].set_text(f"{side}触觉实时采集 · 热力图与曲线")
            plot.figure.text(0.035, 0.845, f"录制目录：{recorder.directory.name}",
                             fontsize=10, color="#52647e")
            plot.figure.canvas.mpl_connect("close_event", self.close)
            self.plots[source] = plot
        # Do not start FingertipArrays' independent BLE/demo display timer.
        self.timer = self.plots["glove"].figure.canvas.new_timer(interval=max(1, round(1000 / args.fps)))
        self.timer.add_callback(self.tick)
        self.worker = threading.Thread(target=self._record, name="tactile-recording")

    def _record(self):
        from modules.capture.common.capture import run
        try:
            asyncio.run(run(self.args, self.recorder, preview=self.state))
        except Exception as exc:
            self.state.error = exc
        finally:
            self.state.done.set()

    def start(self):
        self._previous_sigint = signal.signal(signal.SIGINT, self._on_interrupt)
        self.worker.start()
        self.timer.start()

    def _on_interrupt(self, signum, frame):
        # Tk swallows KeyboardInterrupt in callbacks. A plain flag also avoids
        # re-entering threading.Event's lock if a signal interrupts close().
        self._interrupted = True

    def tick(self):
        try:
            counts = self.recorder.counts
            prefix = "模拟数据 · " if self.args.demo else ""
            for source, plot in self.plots.items():
                sample = self.state.take_latest(source)
                if sample is not None:
                    receipt = sample.received_monotonic_ns / 1e9
                    self.last_receipt[source] = receipt
                    elapsed = max(0, receipt - self.started)
                    plot.update_frame(sample.data["adc"], now=plot.started + elapsed)
                status = "等待触觉数据"
                if source in self.last_receipt:
                    age = max(0, time.perf_counter() - self.last_receipt[source])
                    status = "实时接收" if age < 1 else f"已 {age:.1f} 秒无新触觉数据"
                recorded = f"已录触觉 {counts[source]} 帧"
                if not getattr(self.args, "video_tactile", False):
                    recorded += f" / 动捕 {counts['mocap']} 帧"
                plot.status.set_text(f"{prefix}{status} · {recorded}"
                                     " · 关闭窗口或 Ctrl+C 停止并保存")
                plot.figure.canvas.draw_idle()
        except Exception as exc:
            self.state.error = exc
            self.close()
            self.close_plots()
            return False
        if self._interrupted:
            self.close()
        if self.state.done.is_set():
            self.timer.stop()
            self.close_plots()
            return False
        return True

    def close_plots(self, excluding=None):
        if self.closing_plots:
            return
        self.closing_plots = True
        try:
            for plot in self.plots.values():
                if plot.figure.canvas is not excluding:
                    plot.close()
                    self.plt.close(plot.figure)
        finally:
            self.closing_plots = False

    def close(self, event=None):
        self.state.stop.set()
        if event is not None:
            self.timer.stop()
            self.close_plots(excluding=event.canvas)

    def finish(self):
        try:
            self.close()
            self.timer.stop()
            if self.worker.ident is not None:
                self.worker.join()
            self.close_plots()
        finally:
            # Keep the handler through join so another Ctrl+C cannot cause
            # Recorder.close() while the worker is still draining samples.
            if self._previous_sigint is not None:
                signal.signal(signal.SIGINT, self._previous_sigint)
                self._previous_sigint = None
        if self.state.error is not None:
            raise self.state.error


def run_with_tactile_preview(args, recorder):
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    live = LiveTactileCapture(plt, args, recorder)
    try:
        live.start()
        plt.show()
    finally:
        live.finish()
