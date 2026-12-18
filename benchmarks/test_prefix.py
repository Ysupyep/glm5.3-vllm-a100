"""Offline tests of the paired prefix scenario. No service or HTTP client needed."""
import argparse
from contextlib import contextmanager
import json
import re
import unittest

import prefix


class Fixture:
    def __init__(self, argv=(), omit=False):
        p = argparse.ArgumentParser()
        p.set_defaults(run_id="local-fixture", seed=1, max_model_len=524288)
        prefix.configure(p)
        self.args = p.parse_args(argv)
        self.logs, self.rows, self.prompts = [], [], []
        self.log = self.logs.append
        self.phase = None
        self.omit = omit
        self.bad_answer = False
        self.skew = False

    def checkpoint(self):
        pass

    @contextmanager
    def window(self, name):
        assert self.phase is None
        self.phase = name
        try:
            yield
        finally:
            self.phase = None

    def count(self, messages):
        assert not self.phase
        return 16 + len(messages[0]["content"])

    def chat(self, messages, max_tokens, extra, temperature):
        assert self.phase and extra["response_format"]["type"] == "json_object"
        assert max_tokens == self.args.prefix_output and temperature == 0
        text = messages[0]["content"]
        repeat = any(msg[:24] == text[:24] for msg in self.prompts)
        self.prompts.append(text)
        selected = re.search(r"本次只查(.)组", text)[1]
        ticket, count = re.search(selected + r"组 工单 (QC-\d+)，已确认 (\d+)", text).groups()
        return {
            "content": json.dumps({"ticket": ticket, "confirmed": int(count) + self.bad_answer}),
            "triggers": [], "done": True, "finish_reason": "stop",
            "ttft_s": 1 if repeat else 4,
            "prompt_tokens": len(text) + 16 + int(self.skew and repeat),
            "cached_tokens": None if self.omit else (len(text) - 48 if repeat else 0),
        }

    def record(self, r, **tags):
        self.rows.append((self.phase, r, tags))


class PrefixTest(unittest.TestCase):
    def test_balanced_different_questions_and_matching_controls(self):
        b = Fixture()
        result = prefix.run(b)
        self.assertEqual(result["valid_pairs"], 2)
        self.assertEqual(result["evidence_counts"], {"more_cached": 2})
        self.assertEqual(result["median_ttft_saved_s"], 3)
        self.assertEqual(result["median_ttft_reduction_pct"], 75)
        self.assertEqual(len(b.prompts), 6)
        self.assertEqual([t["prefix_role"] for _, _, t in b.rows],
                         ["prime", "reuse", "control", "prime", "control", "reuse"])
        self.assertEqual(b.prompts[0][:-3], b.prompts[1][:-3])
        self.assertNotEqual(b.prompts[0][-3:], b.prompts[1][-3:])
        self.assertEqual(b.prompts[1][22:], b.prompts[2][22:])
        self.assertNotEqual(b.prompts[1][:22], b.prompts[2][:22])
        self.assertNotEqual(b.prompts[0][:22], b.prompts[3][:22])
        for _, row, tags in b.rows:
            self.assertLessEqual(abs(tags["calibrated_tokens"] - 4096), 32)
            self.assertEqual(row["prompt_tokens"], tags["calibrated_tokens"])
        self.assertNotIn("QC-", json.dumps(result))

    def test_missing_usage_details_allows_timing_only(self):
        b = Fixture(["--prefix-tokens", "1024", "--pairs", "1"], omit=True)
        result = prefix.run(b)
        self.assertEqual(result["valid_pairs"], 1)
        self.assertEqual(result["evidence_counts"], {"unknown": 1})
        self.assertNotIn("cached_tokens_delta", result["pairs"][0])

    def test_first_failed_group_stops_future_requests(self):
        b = Fixture()
        b.bad_answer = True
        result = prefix.run(b)
        self.assertEqual(len(b.rows), 1)
        self.assertIn("PREFIX_WRONG_ANSWER", b.rows[0][1]["triggers"])
        self.assertEqual(result["valid_pairs"], 0)
        self.assertIsNone(result["median_ttft_reduction_pct"])

    def test_mismatched_usage_invalidates_pair(self):
        b = Fixture()
        b.skew = True
        self.assertEqual(prefix.run(b)["valid_pairs"], 0)
        self.assertIn("PREFIX_LENGTH_MISMATCH", b.rows[-1][1]["triggers"])

    def test_reuse_slower_and_no_more_cached(self):
        def row(ttft):
            return {"ttft_s": ttft, "triggers": [], "cached_tokens": 0, "prompt_tokens": 100}
        data = prefix._compare(1, {"prime": row(5), "control": row(2), "reuse": row(3)})
        self.assertEqual(data["ttft_saved_s"], -1)
        self.assertEqual(data["ttft_reduction_pct"], -50)
        self.assertEqual(data["evidence"], "no_advantage")

    def test_no_generation_when_calibration_fails(self):
        b = Fixture()
        b.count = lambda messages: 1024
        with self.assertRaises(ValueError):
            prefix.run(b)
        self.assertFalse(b.rows)

    def test_rematch_control_nonce_on_tokenizer_variation(self):
        b = Fixture(["--pairs", "1"])
        count = b.count
        first_nonce = prefix._nonce(b.args, 1, 1)
        b.count = lambda m: count(m) + int(first_nonce in m[0]["content"])
        result = prefix.run(b)
        self.assertEqual(result["valid_pairs"], 1)
        self.assertNotIn(first_nonce, b.prompts[2])
        self.assertIn(prefix._nonce(b.args, 1, 2), b.prompts[2])

    def test_limits_and_window(self):
        for flag, value in (("--pairs", "0"), ("--pairs", "13"), ("--prefix-tokens", "960"),
                            ("--prefix-tokens", "131073"), ("--prefix-output", "4097")):
            with self.subTest(flag=flag, value=value), self.assertRaises(ValueError):
                prefix.validate(Fixture([flag, value]).args)
        b = Fixture()
        b.args.max_model_len = b.args.prefix_tokens + b.args.prefix_output
        with self.assertRaises(ValueError):
            prefix.validate(b.args)

    def test_reject_duplicate_field_wrong_type_and_incomplete(self):
        args = Fixture().args
        expected = {"ticket": "QC-1", "confirmed": 12}
        for content in ('{"ticket":"QC-1","confirmed":0,"confirmed":12}',
                        '{"ticket":"QC-1","confirmed":12.0}', "[]", "no"):
            row = {"content": content, "finish_reason": "stop", "triggers": [],
                   "ttft_s": 1.0, "prompt_tokens": 4096}
            prefix._check(row, expected, args)
            self.assertEqual(row["triggers"], ["PREFIX_INCOMPLETE", "PREFIX_WRONG_ANSWER"])


if __name__ == "__main__":
    unittest.main()
