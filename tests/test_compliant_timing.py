"""Offline regression tests for live timing diagnostics."""

from io import BytesIO
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class TimingReportTests(unittest.TestCase):
    def setUp(self):
        import compliant_timing
        self.report = compliant_timing.timing_report

    def test_failed_first_check_is_not_reported_as_a_send(self):
        # Previous stage ended ten seconds earlier. Exclude the restart and
        # keep the failed send attempt separate from completed send intervals.
        log = dict(
            tick_stage=["hover", "descend", "descend", "descend"],
            send_mark_s=[1., 11., 11.005, np.nan],
            first_check_s=[.999, 10.999, 11.004, 11.016193],
            sdk_start_s=[1., 11., 11.005, np.nan], sdk_end_s=[1.001, 11.001, 11.008, np.nan],
            wake_s=[.998, 10.998, 11.003, 11.009],
            servo_exit_s=[1.001, 11.001, 11.008, 11.017],
            wake_cpu_s=[.20, .22, .23, .24], servo_exit_cpu_s=[.201, .221, .231, .241],
            read_start_s=[.998, 10.998, 11.003, 11.009],
            read_end_s=[.9981, 10.9982, 11.0032, 11.0158],
        )
        with BytesIO() as data:
            np.savez(data, **log)
            data.seek(0)
            with np.load(data) as archive:
                report = self.report(archive)
        self.assertIn("首次检查 11.193 ms", report)
        self.assertIn("上一帧 SDK 3.000 ms", report)
        self.assertIn("墙钟 8.000 ms", report)
        self.assertIn("CPU 1.000 ms", report)
        self.assertIn("读取缓存 6.800/6.602/6.800", report)
        self.assertIn("发送间隔 —/5.000/5.000", report)
        self.assertNotIn("nan", report)

    def test_last_slow_segment_compares_its_own_thread_cpu(self):
        log = dict(tick_stage=["hover"], wake_s=[1.], wake_cpu_s=[.10],
                   read_end_s=[1.0001], read_end_cpu_s=[.1001],
                   force_ready_s=[1.0079], force_ready_cpu_s=[.1009],
                   admittance_ready_s=[1.008], admittance_ready_cpu_s=[.101],
                   servo_call_s=[1.0085], servo_call_cpu_s=[.1015],
                   servo_exit_s=[1.009], servo_exit_cpu_s=[.102])
        report = self.report(log)
        self.assertIn("补偿与滤波段", report)
        self.assertIn("墙钟 7.800 ms", report)
        self.assertIn("CPU 0.800 ms", report)

    def test_latest_checkpoint_and_restart(self):
        log = dict(tick_stage=["a", "a"], send_mark_s=[1., np.nan],
                   first_check_s=[.999, 1.002], deadline_check_s=[.9995, 1.012])
        self.assertIn("二次检查 12.000 ms", self.report(log))
        log["send_mark_s"][-1] = 1.013
        self.assertIn("发送标记 13.000 ms", self.report(log))
        log["tick_stage"][-1] = "b"
        self.assertNotIn("13.000", self.report(log))

    def test_old_and_incomplete_logs(self):
        log = dict(tick_stage=["hover", "hover"], wake_s=[1., 1.005],
                   force_ready_s=[1.001, 1.006], admittance_ready_s=[1.002, np.nan],
                   servo_call_s=[1.003, np.nan], servo_return_s=[1.004, np.nan])
        report = self.report(log)
        self.assertIn("力处理 1.000/1.000/1.000", report)
        self.assertIn("导纳段 —/1.000/1.000", report)
        self.assertNotIn("CPU", report)
        self.assertNotIn("发送间隔", report)
        for incomplete in ({}, dict(tick_stage=[]), dict(tick_stage=["a"], wake_s=[1.])):
            self.assertIn("暂无", self.report(incomplete))
