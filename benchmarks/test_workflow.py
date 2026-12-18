"""本地协议与工单真值测试。无需模型、网络、GPU 或第三方依赖。"""
import argparse
import contextlib
import json
from threading import Barrier, Lock
import unittest

if __package__:
    from . import workflow as wf
else:
    import workflow as wf


def settings(*args):
    parser = argparse.ArgumentParser()
    wf.configure(parser)
    parser.set_defaults(seed=53, max_model_len=524288)
    return parser.parse_args(args)


class LocalBench:
    """模拟完美回答，检查每轮接收的历史。注入错误时不模拟工具执行。"""

    def __init__(self, args, mutate=None):
        self.args = args
        self.records = []
        self.lock = Lock()
        self.mutate = mutate
        self.barrier = Barrier(args.agents)
        self.cases = {}
        self.windows = []
        self.active = False
        self.stop = False
        for i in range(1, args.agents * args.workflow_reps + 1):
            case = wf.make_case(args.seed, i, args.pages, args.distractors)
            self.cases[case.job_id] = (i, case)

    def cancelled(self):
        return self.stop

    def checkpoint(self):
        assert not self.stop

    def log(self, _):
        pass

    @contextlib.contextmanager
    def window(self, label):
        assert not self.active
        self.active = True
        self.windows.append(label)
        try:
            yield
        finally:
            self.active = False

    def record(self, r, **tags):
        assert self.active
        with self.lock:
            self.records.append({**tags, "triggers": list(r["triggers"])})

    def chat(self, messages, **options):
        assert self.active and messages[0]["role"] == "system"
        (key,) = [k for k in self.cases if k in messages[1]["content"]]
        sid, case = self.cases[key]
        assert options["max_tokens"] == self.args.workflow_max_tokens
        n = sum(m["role"] == "tool" for m in messages)
        for i, step in enumerate(case.steps[:n]):
            assistant, reply = messages[2 + i * 2:4 + i * 2]
            assert assistant["role"] == "assistant"
            (call,) = assistant["tool_calls"]
            assert call["id"] == reply["tool_call_id"] == f"req-{sid}-{i}"
            assert call["function"]["name"] == step.name
            assert json.loads(call["function"]["arguments"]) == step.args
            assert reply["role"] == "tool" and json.loads(reply["content"]) == step.reply
        if not n:
            self.barrier.wait(timeout=5)
        r = {"triggers": [], "content": "", "tool_calls": [], "finish_reason": "stop",
             "prompt_tokens": 500 + n * 40, "reasoning_content": "private-test"}
        if n < len(case.steps):
            assert options["tools"] == wf.TOOLS
            assert options["tool_choice"] == self.args.tool_choice
            step = case.steps[n]
            r.update(finish_reason="tool_calls", tool_calls=[{
                "type": "function", "id": f"req-{sid}-{n}",
                "function": {"name": step.name, "arguments": json.dumps(step.args)}}])
        else:
            assert messages[-1]["role"] == "user" and not options.get("tools")
            assert options["extra"] == {"response_format": {"type": "json_object"}}
            r["content"] = json.dumps(case.expected)
        if self.mutate:
            self.mutate(r, n, sid)
        return r


class WorkflowTests(unittest.TestCase):
    def test_bounds(self):
        wf.validate(settings())
        wf.validate(settings("--agents", "32", "--pages", "8", "--distractors", "64"))
        for name, bad in (("--agents", 33), ("--agents", 0), ("--pages", 9),
                          ("--distractors", -1), ("--workflow-reps", 0),
                          ("--workflow-max-tokens", 18000)):
            with self.subTest(name=name, bad=bad), self.assertRaises(ValueError):
                wf.validate(settings(name, str(bad)))

    def test_rule_latest_revision_closed_and_threshold(self):
        def row(key, rev, minutes, state="open", team="a"):
            return dict(id=key, queue=team, rev=rev, state=state, minutes=minutes)
        pages = [[row("z", 1, 80), row("a", 3, 62), row("d", 1, 84)],
                 [row("d", 2, 82, state="closed"), row("a", 2, 24),
                  row("x", 1, 60), row("p", 1, 71, team="b")]]
        result = wf._answer("job", "a", pages, {"policy_id": "policy", "limit_minutes": 60})
        self.assertEqual(result, {"job_id": "job", "queue": "a", "policy_id": "policy",
                                  "open_count": 3, "overdue_ids": ["a", "z"],
                                  "excess_minutes": 22})

    def test_cases_deterministic_and_unique(self):
        a = wf.make_case(1, 1, 1, 0)
        self.assertEqual(a, wf.make_case(1, 1, 1, 0))
        self.assertNotEqual(a, wf.make_case(2, 1, 1, 0))
        self.assertTrue(set(wf._refs(a)).isdisjoint(wf._refs(wf.make_case(1, 2, 1, 0))))
        self.assertGreater(a.expected["excess_minutes"], 0)

    def test_full_history_concurrent(self):
        for choice in ("auto", "required"):
            b = LocalBench(settings("--agents", "3", "--workflow-reps", "2",
                                    "--tool-choice", choice, "--pages", "3"))
            stats = wf.run(b)
            self.assertTrue(stats["passed"])
            self.assertEqual(stats["sessions_passed"], 6)
            self.assertEqual(len(b.records), 36)
            self.assertEqual(len(b.windows), 2)
            self.assertTrue(all(s["valid_tool_turns"] == 5 for s in stats["sessions"]))
            self.assertNotIn("private-test", json.dumps([b.records, stats]))

    def test_failed_tool_stops_at_first_error(self):
        for change, code in (
            (lambda r: r.update(tool_calls=[]), "WF_TOOL_COUNT"),
            (lambda r: r["tool_calls"].append({}), "WF_TOOL_COUNT"),
            (lambda r: r["tool_calls"][0].update(id=""), "WF_TOOL_FORMAT"),
            (lambda r: r["tool_calls"][0]["function"].update(name="lookup_policy"), "WF_TOOL_ORDER"),
            (lambda r: r["tool_calls"][0]["function"].update(arguments="bad"), "WF_BAD_ARGUMENT_JSON"),
            (lambda r: r["tool_calls"][0]["function"].update(arguments="{}"), "WF_WRONG_ARGUMENTS"),
            (lambda r: r.update(triggers=["MISSING_DONE"]), "MISSING_DONE"),
        ):
            def mutate(r, n, sid):
                if n == 1:
                    change(r)
            with self.subTest(code=code):
                b = LocalBench(settings("--workflow-reps", "3"), mutate)
                stats = wf.run(b)
                self.assertFalse(stats["passed"])
                self.assertEqual(stats["failures"], {code: 1})
                self.assertEqual(stats["sessions_not_started"], 2)
                self.assertEqual(stats["sessions"][0]["failed_turn"], 2)
                self.assertEqual(len(b.records), 2)

    def test_foreign_cursor_is_flagged(self):
        foreign = wf.make_case(53, 2, 2, 3).steps[1].args["cursor"]

        def mutate(r, n, sid):
            if sid == 1 and n == 1:
                f = r["tool_calls"][0]["function"]
                f["arguments"] = json.dumps({**json.loads(f["arguments"]), "cursor": foreign})

        b = LocalBench(settings("--agents", "2"), mutate)
        result = wf.run(b)
        self.assertEqual(result["sessions_passed"], 1)
        self.assertEqual(result["sessions"][0]["wrong_fields"], ["cursor"])
        self.assertEqual(result["failures"]["WF_FOREIGN_REFERENCE"], 1)
        self.assertNotIn(foreign, json.dumps(result))

    def test_summary_rejects_duplicate_wrong_type_and_count(self):
        expected = {"count": 1}
        for raw in ('{"count":true}', '{"count":1.0}', '{"count":1,"x":3}',
                    '{"count":1,"count":1}', '{"count":NaN}', '[]'):
            self.assertTrue(wf._check_object(raw, expected, {}, 1, True)[0])

        def mutate(r, n, _):
            if r["content"]:
                data = json.loads(r["content"])
                data["excess_minutes"] += 1
                r["content"] = json.dumps(data)
        b = LocalBench(settings(), mutate)
        stats = wf.run(b)
        self.assertEqual(stats["failures"], {"WF_WRONG_SUMMARY": 1})
        self.assertEqual(stats["sessions"][0]["wrong_fields"], ["excess_minutes"])
        self.assertEqual(len(b.records), 5)

    def test_cancel_between_turns(self):
        def mutate(*_):
            b.stop = True
        b = LocalBench(settings(), mutate)
        result = wf.run(b)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failures"], {"WF_CANCELLED": 1})
        self.assertEqual(len(b.records), 1)


if __name__ == "__main__":
    unittest.main()
