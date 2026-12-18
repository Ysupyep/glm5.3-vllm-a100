"""Offline validation of telemetry, load profiles, idle guards, redaction and scoring."""
import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import capacity
import runner
import telemetry
from test_smoke import count


def snapshot(i, running=0, queue=0, success=None):
    tags = 'engine="0",model_name="glm-5.3"'
    values = dict(num_requests_running=running, num_requests_waiting=queue, kv_cache_usage_perc=.02,
                  request_success_total=i if success is None else success, prefix_cache_hits_total=30*i,
                  prefix_cache_queries_total=40*i, num_preemptions_total=2*i,
                  spec_decode_num_drafts_total=10*i, spec_decode_num_draft_tokens_total=20*i,
                  spec_decode_num_accepted_tokens_total=13*i, generation_tokens_total=23*i)
    text = [f'vllm:{k}{{{tags}}} {v}' for k,v in values.items()]
    text.extend(f'vllm:{telemetry.POS}_total{{{tags},position="{pos}"}} {value*i}' for pos,value in enumerate([8,5]))
    text.extend(['vllm:num_requests_running{model_name="unrelated"} 7', 'process_start_time_seconds 123'])
    return "\n".join(text)


def sample(i, **kw):
    return telemetry.parse(snapshot(i, **kw), "glm-5.3")


def mixed_chat(self, messages, **kwargs):
    text = messages[0]["content"]
    left, right, remove = map(int,re.search(r'甲组签收 (\d+) 条，乙组签收 (\d+) 条，两组重复 (\d+) 条',text).groups())
    return dict(content=json.dumps({"unique": left+right-remove}), reasoning_content="hidden",
                tool_calls=[], ttft_s=.2, first_content_s=.36, first_tool_s=None, elapsed_s=.41,
                completion_tokens=30, prompt_tokens=count(messages), triggers=[])


class Tests(unittest.TestCase):
    def test_metrics_math(self):
        z = telemetry.analyze([sample(2), sample(3,running=2,queue=1), sample(4)],2)
        self.assertEqual(z["mtp"],"observed")
        self.assertEqual(z["peak_num_requests_running"],2)
        self.assertEqual(z["peak_num_requests_waiting"],1)
        self.assertEqual(z["acceptance_per_position"],[.8,.5])
        self.assertEqual(z["acceptance_rate"],.65)
        self.assertEqual(z["prefix_hit_fraction"],.75)
        self.assertEqual(z["mean_acceptance_length"],2.3)
        self.assertEqual(z["num_preemptions"],4)
        self.assertFalse(z["service_shared"])

    def test_counters_restart_and_inconsistent_positions(self):
        incomplete = sample(5)
        incomplete.pop(telemetry.POS)
        bad = sample(4)
        bad[telemetry.ACCEPT] = sample(6)[telemetry.ACCEPT]
        restart = sample(3)
        restart["start"] = {():456}
        for points in ([], [sample(0)], [sample(7), sample(1), sample(8)], [sample(1), incomplete],
                       [sample(1), bad], [sample(1), restart], [sample(0), sample(0)]):
            with self.subTest(count=len(points)):
                m = telemetry.analyze(points,1)
                self.assertEqual(m["mtp"],"unverified")
                self.assertNotIn("acceptance_rate",m)

    def test_shared_window(self):
        for series in ([sample(2, running=1), sample(3)], [sample(0), sample(3)]):
            self.assertTrue(telemetry.analyze(series,1)["service_shared"])

    def test_goodput_includes_failures_and_slow_requests(self):
        args = SimpleNamespace(slo_ttft=.3, slo_total=3)
        r = dict(ttft_s=.1, elapsed_s=.5, completion_tokens=50, triggers=[])
        rows = [r, dict(r,ttft_s=.4), dict(r,elapsed_s=4), dict(r,triggers=["HTTP_503"])]
        z = runner.summarize(rows, 5, args)
        self.assertEqual(z["slo_fraction"], .25)
        self.assertEqual(z["goodput_qps"], .2)
        self.assertEqual(z["aggregate_tps"], 30)
        self.assertEqual(z["elapsed_s"]["p95"],4)
        self.assertEqual(z["elapsed_s"]["p50"],.5)
        self.assertEqual(z["ttft_s"]["count"],3)

    def test_bad_limits_and_idle_guard(self):
        for flags in ("capacity --levels 1,33", "capacity --levels 2,1", "capacity --seconds 0",
                      "quick --sample-interval nan", "quick --no-metrics --require-idle",
                      "context --lengths 524288", "quick --base-url http://x:y@localhost/v1"):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                runner.plan(runner.cli().parse_args(flags.split()))
        with patch("transport.HTTP.fetch",side_effect=AssertionError("network")), redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(["quick","--dry-run"]),0)

    def test_mixed_schema(self):
        self.assertTrue(capacity.check_answer('{"unique":1}',1))
        for s in ('{"unique":1.0}', '{"unique":true}', '[["unique",1]]', '{"unique":1,"unique":1}', 'null'):
            self.assertFalse(capacity.check_answer(s,1))

    def execute(self, metrics, flags, response=mixed_chat):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch("transport.HTTP.preflight",return_value={"version":"0.31.0"}), \
                patch("transport.HTTP.fetch",side_effect=metrics), \
                patch("transport.HTTP.count",side_effect=count), \
                patch("transport.HTTP.chat",response):
            rc = runner.main(["capacity","--base-url","http://127.0.0.1:1/v1","--mode","mixed",
                              "--output-dir",tmp,"--warmup","0","--levels","1,2","--waves","4",*flags])
            path = next(Path(tmp).glob("*/summary.json"))
            data = json.loads(path.read_text(encoding="utf-8"))
            html = (path.parent/"report.html").read_text(encoding="utf-8")
            for f in path.parent.iterdir():
                self.assertNotIn("hidden",f.read_text(encoding="utf-8"))
            return rc, data, html

    def test_busy_no_generation(self):
        def fail(*_a, **_k):
            raise AssertionError("no generation allowed")
        for seq in ([snapshot(0,running=1)], [snapshot(0),snapshot(1,queue=1),snapshot(1)],
                    ["malformed"], [snapshot(0),ValueError("no metrics")]):
            rc, data, _ = self.execute(seq, ["--require-idle"], fail)
            self.assertEqual(rc,2)
            self.assertFalse(data["passed"])
            self.assertEqual(data["phases"],[])
            self.assertNotIn("AssertionError", data["error"])

    def test_mixed_and_html(self):
        rc, data, html = self.execute([snapshot(i) for i in (0,0,4,4,12)],
                                       ["--require-idle","--slo-total","0.3"])
        self.assertEqual(rc,0)
        self.assertEqual(len(data["phases"]),2)
        p = data["phases"][1]
        self.assertEqual(p["metrics"]["acceptance_rate"],.65)
        self.assertEqual(p["by_input"]["4096"]["requests"],2)
        self.assertEqual(p["by_input"]["1024"]["requests"],6)
        self.assertEqual(p["slo_passed"],0)
        self.assertIn("65.0%",html)
        self.assertIn("达标 QPS",html)

    def test_failed_load_stops_increase(self):
        def wrong(*args,**kwargs):
            return dict(mixed_chat(*args,**kwargs),content='{"unique":-1}')
        rc, data, _ = self.execute([], ["--no-metrics"], wrong)
        self.assertEqual(rc,1)
        self.assertEqual(len(data["phases"]),1)
        self.assertEqual(data["phases"][0]["requests"],1)
        self.assertEqual(data["phases"][0]["triggers"],{"CAPACITY_WRONG_TOTAL":1})
        self.assertEqual(data["phases"][0]["aggregate_tps"],0)

    def test_duration_finishes_inflight(self):
        clock = [0]
        original = capacity.time
        args = runner.cli().parse_args(["capacity","--levels","1","--mode","mixed","--seconds","5"])
        runner.plan(args)
        args.run_id = "local"
        done = []
        def chat(*_,**kwargs):
            clock[0] += 3
            return dict(triggers=[],prompt_tokens=1024 if not done else 4096, content=json.dumps(
                {"unique": (20+(args.seed+17*len(done))%10000%60)+(11+(args.seed+17*len(done))%10000%37)
                 -(10+(args.seed+17*len(done))%10000%10)}))
        bench = SimpleNamespace(args=args, chat=chat, cancelled=lambda:False,
                                record=lambda r,**tags:done.append(tags))
        with patch.object(capacity,"time",SimpleNamespace(monotonic=lambda:clock[0])):
            self.assertTrue(capacity.exercise(bench,1,{1024:1,4096:2}))
        self.assertIs(capacity.time,original)
        self.assertEqual((len(done),clock[0]),(2,6))


if __name__ == "__main__":
    unittest.main()
