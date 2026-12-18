"""只用本地合成账本验证分词校准、答案及报告。"""
import argparse
from contextlib import contextmanager
import json
import re
import unittest

if __package__:
    from . import context
else:
    import context


def settings(*argv):
    parser = argparse.ArgumentParser()
    parser.set_defaults(max_model_len=524288, run_id="mock", seed=812)
    context.configure(parser)
    return parser.parse_args(argv)


def solve(messages):
    """独立从提示词提取字段，不读取样本生成器的答案。"""
    text = messages[0]["content"]
    key = re.search(r"目标工单 (\d+)", text)[1]
    rows = [line.split() for line in text.split("账本开始\n")[1].split("\n账本结束")[0].splitlines()]
    batch, base = next(r[2:] for r in rows if r[:2] == ["工单", key])
    versions = [r[2:] for r in rows if r[:2] == ["复核", batch]]
    version, review, added = max(versions, key=lambda row: int(row[0]))
    assert len(versions) == 2 and version != versions[-1][0]
    deduct, stamp = next(r[2:] for r in rows if r[:2] == ["核销", review])
    return dict(batch=batch, base=int(base), version=int(version), review=review,
                added=int(added), deduct=int(deduct), stamp=stamp,
                net=int(base)+int(added)-int(deduct))


class FakeBench:
    def __init__(self, *argv):
        self.args = settings(*argv)
        self.records = []
        self.phase = None
        self.mode = "ok"
        self.requests = 0

    def log(self, text):
        pass

    def checkpoint(self):
        pass

    def count(self, messages):
        # 模板开销和可变长度正文。无需访问 /tokenize。
        return 39 + len(messages[0]["content"].encode("utf-8")) // 2

    @contextmanager
    def window(self, name):
        self.phase = name
        yield
        self.phase = None

    def chat(self, messages, max_tokens, temperature, extra):
        self.requests += 1
        count = self.count(messages)
        assert self.phase and max_tokens == self.args.output
        assert count + max_tokens <= self.args.max_model_len
        assert extra["response_format"]["type"] == "json_object" and temperature == 0
        result = solve(messages)
        if self.mode == "wrong":
            result["net"] += 1
        return {"triggers": ["MISSING_DONE"] if self.mode == "missing" else [],
                "content": json.dumps(result), "prompt_tokens": count+(200 if self.mode == "drift" else 0)}

    def record(self, r, **tags):
        assert self.phase
        self.records.append((r, tags))


class ContextTest(unittest.TestCase):
    def test_workload(self):
        for seed in range(20):
            first = context.Ledger(seed, "a")
            other = context.Ledger(seed, "b")
            messages = first.messages(160)
            self.assertEqual(first.expected, solve(messages))
            self.assertEqual(first.expected, solve(other.messages(160)))
            self.assertNotEqual(messages, other.messages(160))
            self.assertEqual(messages, context.Ledger(seed, "a").messages(160))
            self.assertNotIn(f'"net": {first.expected["net"]}', messages[0]["content"])

    def test_validate(self):
        for argv in (["--lengths", "1024"], ["--lengths", "524288"],
                     ["--lengths", "4096,4096"], ["--reps", "0"], ["--output", "-3"]):
            with self.assertRaises(ValueError):
                context.validate(settings(*argv))

    def test_size_groups_and_max_window(self):
        b = FakeBench("--lengths", "2048,4096,16384,131072,523264")
        context.validate(b.args)
        result = context.run(b)
        self.assertEqual(len(b.records), 5)
        for target, group, (response, tags) in zip(b.args.lengths, result["levels"], b.records):
            self.assertLessEqual(abs(tags["calibrated_tokens"] - target), context.TOLERANCE)
            self.assertEqual(group["passed"], 1)
            self.assertEqual(response["triggers"], [])
            self.assertEqual(group["field_hits"], dict.fromkeys(context.FIELDS, 1))
        json.dumps(result, allow_nan=False)

    def test_strict_json(self):
        data = context.Ledger(2, "run").expected
        answer = json.dumps(data)
        for bad in ("[]", "x", '{"base":0,' + answer[1:], "true", "{}", "null",
                    json.dumps(dict(data, extra=0)), json.dumps(dict(data, net=float(data["net"])))):
            self.assertIsNotNone(context.score(bad, data)[0])

    def test_timeout_stops_larger_inputs(self):
        b = FakeBench("--lengths", "2048,131072", "--reps", "3")
        b.chat = lambda *a, **kw: {"triggers": ["FIRST_TOKEN_TIMEOUT"]}
        result = context.run(b)
        self.assertEqual(len(b.records), 1)
        self.assertEqual(result["levels"][0]["requests"], 1)
        self.assertEqual(len(result["levels"]), 1)

    def test_bad_count_stops_before_inference(self):
        b = FakeBench()
        b.count = lambda _: 100
        with self.assertRaises(ValueError):
            context.run(b)
        self.assertEqual(b.requests, 0)

    def test_partial_answer_and_transport(self):
        for mode, failure, matched in (("wrong", "CONTEXT_WRONG_VALUE", 7),
                                       ("missing", "MISSING_DONE", 0),
                                       ("drift", "CONTEXT_LENGTH_MISMATCH", 0)):
            b = FakeBench("--lengths", "8192", "--reps", "2")
            b.mode = mode
            level = context.run(b)["levels"][0]
            self.assertEqual(level["passed"], 0)
            self.assertEqual(sum(level["field_hits"].values()), 2*matched)
            self.assertEqual(level["group_hits"]["calculation"], 0)
            self.assertEqual(b.records[0][0]["triggers"], [failure])
            self.assertNotEqual(b.records[0][1]["sample_seed"], b.records[1][1]["sample_seed"])


if __name__ == "__main__":
    unittest.main()
