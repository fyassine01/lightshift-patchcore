"""Logic of scripts/smoke_multiworker.py, with fake servers: no process is started and no port is opened."""
import contextlib
import importlib.util
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from lightshift.paths import ROOT_DIR

spec = importlib.util.spec_from_file_location("smoke_multiworker", ROOT_DIR / "scripts" / "smoke_multiworker.py")
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


class FakeServer:
    """Worker 2 starts answering `late` seconds after the first prediction; None = never."""

    def __init__(self, late, score=lambda pid: 1.0):
        self.late, self.score, self.start, self.n, self.lock = late, score, None, 0, threading.Lock()

    def call(self, base, path, body=None, token=None, timeout=60):
        if path.startswith("/demo/calibration-set"):
            return {"images": []}, "1"
        if path == "/calibrate":
            return {"calibration_id": "c"}, "1"
        if path.startswith("/demo/sample"):
            return {"image": ""}, "1"
        with self.lock:
            self.start = self.start or time.monotonic()
            self.n += 1
            ready = self.late is not None and time.monotonic() - self.start >= self.late
            pid = "2" if ready and self.n % 2 else "1"
        return {"adapted": {"calibration_id": "c", "score": self.score(pid)}}, pid


def run(server, seconds):
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out), \
            mock.patch.multiple(smoke, call=server.call, start_server=mock.Mock(), wait_healthy=mock.Mock(),
                                stop_tree=mock.Mock()), \
            mock.patch.object(smoke.tempfile, "mkdtemp", return_value=tmp), \
            mock.patch.dict(smoke.os.environ, {"GITHUB_ACTIONS": ""}):
        code = smoke.main(["--store", str(Path(tmp) / "store"), "--max-seconds", str(seconds)])
    return code, json.loads(out.getvalue())


class SmokeMultiworkerTest(unittest.TestCase):
    def test_a_late_worker_is_waited_for(self):
        code, result = run(FakeServer(late=1.0), seconds=20)
        self.assertEqual((code, result["status"], result["worker_pids_seen"]), (0, "PASS", 2))

    def test_a_missing_worker_still_fails(self):
        code, result = run(FakeServer(late=None), seconds=0.5)
        self.assertEqual((code, result["status"]), (1, "FAIL"))
        self.assertIn("only 1 worker(s)", result["reason"])

    def test_workers_that_disagree_still_fail(self):
        code, result = run(FakeServer(late=0, score=float), seconds=5)
        self.assertEqual((code, result["status"]), (1, "FAIL"))
        self.assertIn("disagree", result["reason"])


if __name__ == "__main__":
    unittest.main()
