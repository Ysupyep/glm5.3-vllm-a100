"""模拟 HTTP 连接和单调时钟，直接验证 transport.HTTP 的流解析与超时边界。"""
import http.client
import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from transport import HTTP


def event(obj):
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n"


def frame(finish=None, **delta):
    return event({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})


ROLE = frame(role="assistant", content="")
TEXT = frame(content="正文")
STOP = frame("stop")
LENGTH = frame("length")
USAGE = event({"choices": [], "usage": {"prompt_tokens": 24, "completion_tokens": 4,
                                         "total_tokens": 28, "prompt_tokens_details": {"cached_tokens": 16}}})
DONE = b"data: [DONE]\n"


class Transport(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(base_url="http://127.0.0.1:1/v1", model="glm-5.3",
                                    max_model_len=524288, connect_timeout=2, first_token_timeout=3,
                                    idle_timeout=2, request_timeout=10)
        self.http = HTTP(self.args, None)
        self.http.open = MagicMock()
        self.con = self.http.open.return_value
        self.con.sock.fileno.return_value = 1
        self.resp = self.con.getresponse.return_value.__enter__.return_value
        self.resp.status = 200

    def chat(self, *lines, fixed=False, limit=4):
        # 每次 readline 用时 125 ms，首个真实增量、正文、流结束均可精确断言。
        now = 0
        stream = iter(lines)

        def readline(size):
            nonlocal now
            now += 0.125
            line = next(stream, b"")
            if isinstance(line, Exception):
                raise line
            return line

        self.resp.readline.side_effect = readline
        with patch("transport.time") as clock:
            clock.perf_counter.side_effect = lambda: now
            result = self.http.chat([{"role": "user", "content": "核查"}], max_tokens=limit, fixed=fixed)
        self.con.close.assert_called()
        return result

    def test_role_and_keepalive_are_not_tokens(self):
        r = self.chat(ROLE, b": heartbeat\n", frame(reasoning="先"), frame(reasoning_content="查"),
                      TEXT, frame(content="结束"), STOP, USAGE, DONE)
        self.assertEqual(r["triggers"], [])
        self.assertEqual(r["reasoning_content"], "先查")
        self.assertEqual(r["content"], "正文结束")
        self.assertEqual((r["ttft_s"], r["first_reasoning_s"], r["first_content_s"]), (.375, .375, .625))
        self.assertEqual((r["token_chunks"], r["cached_tokens"]), (4, 16))
        self.assertEqual((r["elapsed_s"], r["decode_s"], r["decode_tps"]), (1.125, .375, 8))
        self.assertTrue(r["output_complete"])

    def test_no_decode_rate_from_one_chunk(self):
        r = self.chat(ROLE, TEXT, STOP, USAGE, DONE)
        self.assertEqual(r["ttft_s"], r["first_content_s"])
        self.assertIsNone(r["first_reasoning_s"])
        self.assertIsNone(r["decode_tps"])

    def test_incomplete_streams_and_bad_usage(self):
        bad_total = event({"usage": {"prompt_tokens": 24, "completion_tokens": 4, "total_tokens": 99}})
        for trigger, tail in [
            ("MISSING_USAGE", (STOP, DONE)),
            ("INCONSISTENT_USAGE", (STOP, bad_total, DONE)),
            ("MISSING_DONE", (STOP, USAGE)),
            ("MISSING_FINISH_REASON", (USAGE, DONE)),
            ("STREAM_INTERRUPTED", (http.client.IncompleteRead(b""),)),
            ("STREAM_ERROR_EVENT", (event({"error": {"message": "模拟服务报错"}}),)),
            ("BAD_SSE_EVENT", (b"data: {bad json}\n",)),
            ("BAD_SSE_EVENT", (STOP, TEXT, USAGE, DONE)),
        ]:
            with self.subTest(trigger=trigger):
                r = self.chat(TEXT, *tail)
                self.assertEqual(r["http_status"], 200)
                self.assertIn(trigger, r["triggers"])
                self.assertFalse(r["output_complete"])

    def test_impossible_usage_has_no_decode_rate(self):
        for p, n, total in ((24, 4, 99), (0, 4, 4), (24, 8, 32)):
            usage = event({"usage": dict(prompt_tokens=p, completion_tokens=n, total_tokens=total)})
            r = self.chat(TEXT, TEXT, STOP, usage, DONE)
            self.assertIn("INCONSISTENT_USAGE", r["triggers"])
            self.assertFalse(r["usage_valid"])
            self.assertIsNone(r["decode_tps"])

    def test_reasoning_without_required_answer(self):
        r = self.chat(frame(reasoning="尚未回答"), STOP, USAGE, DONE)
        self.assertIn("EMPTY_RESPONSE", r["triggers"])
        self.assertIsNone(r["first_content_s"])

    def test_length_is_expected_only_for_exact_fixed_output(self):
        r = self.chat(TEXT, LENGTH, USAGE, DONE, fixed=True)
        self.assertEqual(r["triggers"], [])
        self.assertTrue(r["stream_complete"])
        self.assertFalse(r["output_complete"])
        body = json.loads(self.con.request.call_args.args[2])
        self.assertTrue(body["ignore_eos"])
        self.assertEqual(body["min_tokens"], body["max_tokens"])
        r = self.chat(TEXT, LENGTH, USAGE, DONE, fixed=True, limit=5)
        self.assertIn("FIXED_LENGTH_MISMATCH", r["triggers"])
        r = self.chat(TEXT, LENGTH, USAGE, DONE)
        self.assertEqual(r["triggers"], ["TRUNCATED_OUTPUT"])
        self.assertFalse(r["output_complete"])

    def test_connection_and_authorization(self):
        self.con.connect.side_effect = TimeoutError()
        self.assertEqual(self.chat()["triggers"], ["CONNECT_TIMEOUT"])
        self.con.connect.side_effect = None
        self.resp.status = 401
        r = self.chat()
        self.assertFalse(r["accepted"])
        self.assertEqual(r["triggers"], ["HTTP_401"])
        with self.assertRaisesRegex(ValueError, "HTTP 401"):
            self.http.preflight()

    def test_first_token_idle_and_overall_limits(self):
        self.args.first_token_timeout = .3
        r = self.chat(ROLE, frame(), TEXT)
        self.assertEqual(r["triggers"], ["FIRST_TOKEN_TIMEOUT"])
        self.assertIsNone(r["ttft_s"])
        self.args.idle_timeout = .2
        r = self.chat(TEXT, b": heartbeat\n", TEXT)
        self.assertEqual(r["triggers"], ["STREAM_IDLE_TIMEOUT"])
        self.args.request_timeout = .3
        r = self.chat(TEXT, TEXT, TEXT)
        self.assertEqual(r["triggers"], ["REQUEST_TIMEOUT"])

    def test_preflight_requires_version_and_model_window(self):
        for ver, model, window in [
            ("0.30.0", "glm-5.3", 524288),
            ("0.31.0", "other", 524288),
            ("0.31.0", "glm-5.3", 65536),
        ]:
            with self.subTest(version=ver, model=model, window=window):
                self.resp.read.side_effect = [b"", json.dumps({"version": ver}).encode(),
                                              json.dumps({"data": [{"id": model, "max_model_len": window}]}).encode()]
                with self.assertRaises(ValueError):
                    self.http.preflight()


if __name__ == "__main__":
    unittest.main()
