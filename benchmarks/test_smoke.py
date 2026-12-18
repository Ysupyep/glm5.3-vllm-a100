"""只在本机模拟 vLLM，覆盖 quick 的 HTTP、SSE、评分和落盘路径。

设置 GLM_BENCH_PYZ 可再用同一组样本检查打包产物。模拟计数不代表模型性能。
"""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import context
import workflow


SEED = 53
MODEL = "glm-5.3"
CASE = workflow.make_case(SEED, 1, 2, 3)
THOUGHT = "private-reasoning-must-not-appear-in-results"


def count(messages):
    # 同一规则用于 /tokenize 和 usage，让各场景正常走长度校准。
    return sum(8 + len(m.get("content") or "") for m in messages)


def response(body):
    messages = body["messages"]
    text = messages[0]["content"]
    if text.startswith("交接编号"):
        if not body["ignore_eos"] or body["min_tokens"] != 128 or body["max_tokens"] != 128:
            raise ValueError("固定长度请求参数不符")
        return "capacity", [{"content": "模拟报告"}], "length", 128
    if text == workflow.SYSTEM:
        turns = [m for m in messages if m["role"] == "tool"]
        index = len(turns)
        for i, m in enumerate(turns):
            if m["tool_call_id"] != f"call_{i}" or json.loads(m["content"]) != CASE.steps[i].reply:
                raise ValueError("工具返回与调用步骤不匹配")
        if index < len(CASE.steps):
            step = CASE.steps[index]
            if body["tools"] != workflow.TOOLS or body["tool_choice"] != "auto":
                raise ValueError("工具请求参数不符")
            args = json.dumps(step.args, ensure_ascii=False)
            parts = [
                {"index": 0, "type": "function", "id": f"call_{index}",
                 "function": {"name": step.name, "arguments": args[:5]}},
                {"index": 0, "function": {"arguments": args[5:]}},
            ]
            return "workflow", [{"tool_calls": [p]} for p in parts], "tool_calls", 38
        scenario, answer = "workflow", CASE.expected
    elif text.startswith("模拟账本"):
        # run_id 只影响标记，不参与生成账本答案。
        ledger = context.Ledger(f"ledger-v1/{SEED}/4096/1", "")
        if f"目标工单 {ledger.case}" not in text:
            raise ValueError("账本样本不符")
        scenario, answer = "context", ledger.expected
    elif text.startswith("批次 "):
        group = re.search(r"本次只查([甲乙])组", text)[1]
        ticket, n = re.search(rf"{group}组 工单 (QC-\d+)，已确认 (\d+) 项", text).groups()
        scenario, answer = "prefix", {"ticket": ticket, "confirmed": int(n)}
    else:
        raise ValueError("未知 quick 场景")
    if body.get("tools") or body["response_format"]["type"] != "json_object":
        raise ValueError("结构化输出请求参数不符")
    raw = json.dumps(answer, ensure_ascii=False)
    return scenario, [{"content": raw[:7]}, {"content": raw[7:]}], "stop", 58


class LocalVLLM(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        endpoints = {
            "/health": b"",
            "/version": {"version": "0.31.0"},
            "/v1/models": {"data": [{"id": MODEL, "max_model_len": 524288}]},
        }
        if self.path not in endpoints:
            self.server.errors.append(self.path)
            self.send_error(404)
            return
        self.reply(endpoints[self.path])

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body["model"] != MODEL:
                raise ValueError("模型名不符")
            prompt = count(body["messages"])
            if self.path == "/tokenize":
                self.reply({"count": prompt})
                return
            if (self.path != "/v1/chat/completions" or not body["stream"]
                    or not body["stream_options"]["include_usage"]):
                raise ValueError("流式请求参数不符")
            scenario, parts, finish, out = response(body)
            self.server.scenarios.append(scenario)
            deltas = [{"role": "assistant"}, {"reasoning": THOUGHT}, *parts, {}]
            events = [{"choices": [{"index": 0, "delta": delta,
                                    "finish_reason": finish if not delta else None}]}
                      for delta in deltas]
            events.append({"choices": [], "usage": {"prompt_tokens": prompt,
                           "completion_tokens": out, "total_tokens": out + prompt,
                           "prompt_tokens_details": {"cached_tokens": 0}}})
            payload = "".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events)
            self.reply((payload + "data: [DONE]\n\n").encode(), "text/event-stream")
        except Exception as exc:
            self.server.errors.append(repr(exc))
            self.send_error(400)


# 子进程也只允许访问测试端口，防止入口丢失 --base-url 时回落到默认服务。
PYZ_MAIN = """
import runpy, sys
port = int(sys.argv[1])
def local_only(event, args):
    if event == 'socket.connect' and args[1] != ('127.0.0.1', port):
        raise AssertionError('unexpected connection')
sys.addaudithook(local_only)
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""


class Smoke(unittest.TestCase):
    def exercise(self, pyz=None):
        with tempfile.TemporaryDirectory() as out, ThreadingHTTPServer(("127.0.0.1", 0), LocalVLLM) as svc:
            svc.scenarios, svc.errors = [], []
            server = threading.Thread(target=svc.serve_forever, args=(0.02,), daemon=True)
            server.start()
            args = ["quick", "--base-url", f"http://127.0.0.1:{svc.server_port}/v1",
                    "--no-metrics", "--output-dir", out]
            connect = socket.create_connection

            def local_only(addr, *a, **kw):
                self.assertEqual(addr, svc.server_address)
                return connect(addr, *a, **kw)

            try:
                if pyz:
                    proc = subprocess.run(
                        [sys.executable, "-I", "-B", "-X", "utf8", "-c", PYZ_MAIN,
                         str(svc.server_port), str(Path(pyz).resolve()), *args],
                        env={k:v for k,v in os.environ.items() if k != "GLM53_API_KEY"},
                        cwd=out, timeout=60, capture_output=True, encoding="utf-8")
                    status, log = proc.returncode, proc.stdout + proc.stderr
                else:
                    buf = io.StringIO()
                    with patch.dict(os.environ, GLM53_API_KEY=""), patch("socket.create_connection", local_only), redirect_stdout(buf), redirect_stderr(buf):
                        import runner
                        status = runner.main(args)
                    log = buf.getvalue()
            finally:
                svc.shutdown()
                server.join()
            self.assertEqual(svc.errors, [], log)
            self.assertEqual(status, 0, log)
            self.assertEqual(Counter(svc.scenarios), dict(capacity=3, prefix=3, context=1, workflow=5))
            summaries = list(Path(out).glob("*/summary.json"))
            self.assertEqual(len(summaries), 1, log)
            summary = summaries[0].read_text(encoding="utf-8")
            folder = summaries[0].parent
            html = (folder / "report.html").read_text(encoding="utf-8")
            lines = (folder / "requests.jsonl").read_text(encoding="utf-8")
            self.assertIs(json.loads(summary)["passed"], True, log)
            self.assertIn("<html", html.lower())
            rows = [json.loads(s) for s in lines.splitlines()]
            self.assertEqual(len(rows), 12)
            self.assertTrue(all(not row["triggers"] for row in rows))
            self.assertNotIn(THOUGHT, summary + html + lines + log)

    def test_quick(self):
        self.exercise()
        if os.environ.get("GLM_BENCH_PYZ"):
            with self.subTest(entry="pyz"):
                self.exercise(os.environ["GLM_BENCH_PYZ"])


if __name__ == "__main__":
    unittest.main()
