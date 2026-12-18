"""用 localhost 上的模拟 vLLM 检查两个复测入口以及结果目录的信任边界。"""
from contextlib import redirect_stderr, redirect_stdout
from http.server import ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch

import runner
from test_core import snapshot
from test_smoke import LocalVLLM, THOUGHT


class WithMetrics(LocalVLLM):
    def do_GET(self):
        if self.path == "/metrics":
            self.reply(snapshot(len(self.server.scenarios), running=self.server.busy).encode(), "text/plain")
        else:
            super().do_GET()


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        svc = ThreadingHTTPServer(("127.0.0.1", 0), WithMetrics)
        self.addCleanup(svc.server_close)
        svc.busy, svc.scenarios, svc.errors = 0, [], []
        self.svc = svc
        worker = threading.Thread(target=svc.serve_forever, args=(.02,), daemon=True)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(svc.shutdown)
        self.target = f"http://127.0.0.1:{svc.server_port}/v1"
        self.online = ["--run", "--base-url", self.target]
        connect = socket.create_connection

        def local(addr, *args, **kw):
            self.assertEqual(addr, svc.server_address)
            return connect(addr, *args, **kw)

        guard = patch("socket.create_connection", local)
        self.addCleanup(guard.stop)
        guard.start()
        self.execute("quick", "--base-url", self.target, "--no-metrics")
        self.folder = next(self.root.iterdir())
        svc.scenarios.clear()
        records = list(map(json.loads, (self.folder/"requests.jsonl").read_text(encoding="utf-8").splitlines()))
        self.rows = {row["scenario"]:row for row in records}

    def execute(self, *args, status=0):
        buf = io.StringIO()
        with patch.dict(os.environ, GLM53_API_KEY=""), redirect_stdout(buf), redirect_stderr(buf):
            rc = runner.main([*args, "--output-dir", str(self.root)])
        self.assertEqual(self.svc.errors, [], buf.getvalue())
        self.assertEqual(rc, status, buf.getvalue())
        self.assertNotIn(THOUGHT, buf.getvalue())

    def cmd(self, name):
        return ["replay-" + name, str(self.folder), "--request", str(self.rows[name]["id"])]

    def test_just_one_context_then_one_session(self):
        original = (self.folder/"requests.jsonl").read_bytes()
        self.execute(*self.cmd("context"), *self.online, "--output", "2048")
        self.assertEqual(self.svc.scenarios, ["context"])
        self.execute(*self.cmd("workflow"), *self.online)
        self.assertEqual(self.svc.scenarios, ["context"] + ["workflow"]*5)
        reports = [json.loads(f.read_text(encoding="utf-8")) for f in self.root.glob("*/comparison.json")]
        self.assertEqual(len(reports), 2)
        c = next(r for r in reports if "scored" in r)
        self.assertTrue(c["scored"] and c["passed"])
        self.assertEqual(len(c["replay"]["correct_fields"]), 8)
        w = next(r for r in reports if "session" in r)
        self.assertTrue(w["session"]["passed"])
        self.assertEqual(w["session"]["valid_tool_turns"], 4)
        for key in ("overdue_ids", "excess_minutes"):
            self.assertEqual(w["expected"][key], w["replay_fields"][key])
        self.assertEqual((self.folder/"requests.jsonl").read_bytes(), original)
        self.assertNotIn(THOUGHT, json.dumps(reports))

    def test_archived_url_never_authorizes_a_request(self):
        cfg = self.folder/"summary.json"
        doc = json.loads(cfg.read_text(encoding="utf-8"))
        doc["config"]["base_url"] = "https://example.invalid/v1"
        cfg.write_text(json.dumps(doc), encoding="utf-8")
        with patch("transport.HTTP", side_effect=AssertionError("Unexpected client")):
            for kind in ("context","workflow"):
                self.execute(*self.cmd(kind))
                self.execute(*self.cmd(kind), "--run", status=2)
                self.execute(*self.cmd(kind), *self.online, status=2)
        self.assertEqual(self.svc.scenarios, [])

    def test_busy_or_shifted_token_count_stops_submission(self):
        self.svc.busy = 1
        for kind in ("context","workflow"):
            self.execute(*self.cmd(kind), *self.online, status=2)
        self.svc.busy = 0
        with patch("transport.HTTP.count", return_value=5):
            self.execute(*self.cmd("context"), *self.online, status=2)
        self.assertEqual(self.svc.scenarios, [])


if __name__ == "__main__":
    unittest.main()
