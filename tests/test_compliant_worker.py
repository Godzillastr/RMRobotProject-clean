"""Offline process, interrupt and handoff checks. No devices or SDK connections."""
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import compliant_massage as cm
from scripts import compliant_worker as worker


def fake_execute(plan, cal, frame, robot, cfg, *, check_cancel, on_run_dir, configure_servo, **options):
    """Substitute the hardware boundary in a real, fresh Python process."""
    run = plan.parent / "compliant_run_test"
    run.mkdir()
    on_run_dir(run)
    (run / "received.json").write_text(json.dumps(dict(
        pid=os.getpid(), tuning=configure_servo(), threads=os.environ.get("OPENBLAS_NUM_THREADS"),
        normal=frame["normal_base"].tolist(), thumb=frame["finger_normals_base"][0].tolist(),
        robot=robot, cfg=asdict(cfg), cal=str(cal), **options,
    )))
    status = "completed"
    try:
        if robot["robot_host"] in ("blocked", "stop-failure"):
            print("fake servo started", flush=True)
            end = monotonic() + 5
            while monotonic() < end:
                check_cancel()
                sleep(.002)
            raise AssertionError("worker did not notice cancellation")
        if robot["robot_host"] == "failed":
            raise RuntimeError("servo_joint: 超过 10 ms")
    except BaseException as exc:
        if robot["robot_host"] == "stop-failure":
            status = "stop confirmation failed"
            raise RuntimeError(status) from exc
        status = repr(exc)
        raise
    finally:
        np.savez(run / "compliant_run.npz", status=status, tick_stage=["Hover above"]*2,
                 scheduled_s=[1.,1.005], wake_s=[1.0002,1.0055],
                 send_mark_s=[1.001,np.nan], first_check_s=[1.0009,1.012193])
    return run


class WorkerTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.plan = root / "plan.npz"
        self.cal = root / "cal.json"
        self.cal.write_text("{}")
        self.host = dict(robot_host="offline", robot_port=0, hand_port="fake")
        n = np.array([0., -1., 0.])
        self.frame = dict(normal_base=np.array([0.,0.,1.]), R_base_task=np.eye(3),
                          used_cloud=True, finger_normals_base=np.tile(n,(5,1)),
                          shoulders_base_m=np.zeros((2,3)), finger_weights=np.ones(5)*.2)
        self.cfg = cm.CompliantConfig(thumb_tolerance_m=.01, desired_descend_force_shoulder_n=(.544,-3.737,1.318))
        self.run_dir = root / "compliant_run_test"
        # The launcher starts this script in a separate interpreter. Only the
        # test process replaces the hardware boundary, never the production CLI.
        stub = root / "stub.py"
        stub.write_text(f"""import sys
sys.path[:0] = [{str(ROOT)!r}, {str(ROOT/'tests')!r}]
from test_compliant_worker import cm, worker, fake_execute
cm.execute_compliant = fake_execute
import runpy
runpy.run_path(str(worker._WORKER), run_name='__main__')
""")
        self.enterContext(patch.object(worker, "_WORKER", stub))

    def prepare(self, host="offline", live=True):
        self.host["robot_host"] = host
        np.savez(self.plan, live_start=live, palmar=False, config=json.dumps(self.host),
                 thumb_target_m=np.zeros(3))
        self.digests = {p: cm.bench.digest(p) for p in (self.plan, self.cal)}

    def launch(self):
        return worker.execute_in_process(self.plan, self.cal, self.frame, self.host,
                                         self.cfg, digests=self.digests)

    def test_new_pid_and_checked_arguments(self):
        self.prepare()
        with patch.dict(os.environ, OPENBLAS_NUM_THREADS="7"), redirect_stdout(io.StringIO()):
            run = self.launch()
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "7")
        self.assertEqual(run, self.run_dir)
        got = json.loads((run / "received.json").read_text())
        self.assertNotEqual(got["pid"], os.getpid())
        self.assertIn("CPU", got["tuning"])
        self.assertIn("nice", got["tuning"])
        self.assertEqual(got["threads"], "1")
        self.assertEqual(got["robot"], self.host)
        self.assertEqual(got["cfg"], json.loads(json.dumps(asdict(self.cfg))))
        self.assertEqual(got["normal"], [0.,0.,1.])
        self.assertEqual(got["thumb"], [0.,-1.,0.])
        self.assertEqual(got["cal"], str(self.cal))
        self.assertEqual(got["stages"], "all")
        self.assertFalse(got["pause_at_hover"])
        self.assertFalse(got["record_sleeves"])

    def test_bad_plan_or_changed_calibration_cannot_reach_devices(self):
        self.prepare(live=False)
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "实机|现场"):
            self.launch()
        self.prepare()
        self.cal.write_text("changed")
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "变化|修改"):
            self.launch()
        self.assertFalse(self.run_dir.exists())

    def test_driver_error_still_reports_rejected_frame(self):
        self.prepare("failed")
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaisesRegex(RuntimeError, "超过 10 ms"):
            self.launch()
        self.assertIn("11.193", out.getvalue())
        self.assertIn(str(self.run_dir), out.getvalue())

    def interrupt_after_start(self):
        class InterruptNotebook(io.StringIO):
            def write(self, value):
                if "fake servo started" in value:
                    raise KeyboardInterrupt
                return super().write(value)

        with redirect_stdout(InterruptNotebook()):
            self.launch()

    def test_interrupt_waits_for_worker_cleanup(self):
        self.prepare("blocked")
        with self.assertRaises(KeyboardInterrupt):
            self.interrupt_after_start()
        with np.load(self.run_dir / "compliant_run.npz") as run:
            self.assertIn("KeyboardInterrupt", str(run["status"]))

    def test_stop_failure_is_visible_after_notebook_interrupt(self):
        self.prepare("stop-failure")
        with self.assertRaisesRegex(RuntimeError, "stop confirmation failed"):
            try:
                self.interrupt_after_start()
            except KeyboardInterrupt:
                self.fail("shutdown error hidden by notebook interrupt")

    def test_cancel_before_second_command_stops_and_saves_trace(self):
        from test_compliant_massage import CompliantMassageTests
        args, options, arm, _ = CompliantMassageTests()._mock_run(self.plan.parent)
        def check_cancel():
            if arm.sent:
                raise KeyboardInterrupt
        runs = []
        def configure():
            self.assertFalse(arm.servo_active)
            self.assertFalse(arm.sent)
            return "offline test"
        with self.assertRaises(KeyboardInterrupt):
            cm.execute_compliant(*args, cm.CompliantConfig(zero_samples=1),
                                 check_cancel=check_cancel, on_run_dir=runs.append, configure_servo=configure, **options)
        self.assertEqual(len(arm.sent), 1)
        self.assertFalse(arm.servo_active)
        with np.load(runs[0] / "compliant_run.npz") as run:
            self.assertIn("KeyboardInterrupt", str(run["status"]))
            self.assertEqual(str(run["servo_scheduling"]), "offline test")


class SchedulingTests(unittest.TestCase):
    def test_prefers_idle_physical_core_within_affinity(self):
        busy = {0: .02, 1: .03, 2: .05, 3: .80, 4: .96, 5: .09, 6: 0.}
        siblings = {x: x % 3 for x in busy}
        self.assertEqual(worker._choose_cpu({0,1,2,3,4,5}, busy, siblings), 2)
        self.assertIsNone(worker._choose_cpu({1,4}, busy, siblings))
        self.assertIsNone(worker._choose_cpu({3,4}, busy, siblings))
        self.assertIsNone(worker._choose_cpu({2,3}, {}, siblings))

    def test_unprivileged_worker_reports_fallback_and_preserves_short_switch_interval(self):
        with (patch.object(worker, "_idle_cpu", return_value=2),
              patch.object(os, "sched_setaffinity", side_effect=PermissionError) as pin,
              patch.object(os, "getpriority", return_value=0),
              patch.object(os, "setpriority", side_effect=PermissionError) as nice,
              patch.object(sys, "getswitchinterval", return_value=.0005),
              patch.object(sys, "setswitchinterval") as switch):
            report = worker._configure_servo({})
        pin.assert_called_once_with(0, {2})
        nice.assert_called_once_with(os.PRIO_PROCESS, 0, -5)
        switch.assert_not_called()
        self.assertIn("未绑定", report)
        self.assertIn("nice=0", report)

    def test_tuning_is_current_thread_only_and_does_not_lower_priority(self):
        with (patch.object(worker, "_idle_cpu", return_value=4),
              patch.object(os, "sched_setaffinity") as pin,
              patch.object(os, "getpriority", return_value=-8),
              patch.object(os, "setpriority") as nice,
              patch.object(sys, "getswitchinterval", return_value=.005),
              patch.object(sys, "setswitchinterval") as switch):
            report = worker._configure_servo({})
        pin.assert_called_once_with(0, {4})
        nice.assert_not_called()
        switch.assert_called_once_with(.001)
        self.assertIn("CPU=4", report)
        self.assertIn("nice=-8", report)
