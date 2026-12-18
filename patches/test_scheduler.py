"""Offline tests for the 0.31 scheduler. No CUDA or vLLM installation needed."""
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
SCHEDULER = ROOT / "new/vllm/v1/core/sched/glm53_pp_scheduler.py"


class ScheduleSpy:
    def __init__(self, *, pp=4, v2=True, sync=True, draft=2):
        self.parallel_config = NS(pipeline_parallel_size=pp)
        self.use_pp = pp > 1
        self.use_v2_model_runner = v2
        self.scheduler_config = NS(async_scheduling=not sync)
        spec = None if draft is None else NS(method="mtp", num_speculative_tokens=draft)
        self.vllm_config = NS(speculative_config=spec)
        self.current_step = 1
        self.requests = {}

    def _update_after_schedule(self, output):
        for key, count in output.num_scheduled_tokens.items():
            req = self.requests[key]
            req.num_computed_tokens += count
            req.num_in_flight_tokens += count
            req.is_prefill_chunk = req.num_computed_tokens < req.num_tokens


class Scheduler031Test(unittest.TestCase):
    def setUp(self):
        with patch.dict(sys.modules, {"vllm.v1.core.sched.scheduler": NS(Scheduler=ScheduleSpy)}):
            self.scheduler = runpy.run_path(str(SCHEDULER))["Glm53PPScheduler"]

    def test_eligibility_and_parent_updates(self):
        s = self.scheduler()
        for rid in ("last", "chunk", "fenced", "waiting"):
            s.requests[rid] = NS(num_computed_tokens=0, num_tokens=64, num_in_flight_tokens=0,
                                 next_decode_eligible_step=0, is_prefill_chunk=True)
        s.requests["fenced"].next_decode_eligible_step = 8
        s._update_after_schedule(NS(num_scheduled_tokens={"last": 64, "chunk": 32, "fenced": 64}))
        self.assertEqual([r.next_decode_eligible_step for r in s.requests.values()], [5, 0, 8, 0])
        self.assertEqual([r.num_in_flight_tokens for r in s.requests.values()], [64, 32, 64, 0])
        s.current_step = 2
        s._update_after_schedule(NS(num_scheduled_tokens={"chunk": 32}))
        self.assertEqual(s.requests["chunk"].next_decode_eligible_step, 6)
        s.current_step = 5
        s.requests["last"].num_tokens += 1
        s._update_after_schedule(NS(num_scheduled_tokens={"last": 3}))
        self.assertEqual(s.requests["last"].num_computed_tokens, 67)
        self.assertEqual(s.requests["last"].next_decode_eligible_step, 9)

    def test_reject_untested_configuration(self):
        for kwargs in (dict(pp=2), dict(v2=False), dict(sync=False), dict(draft=1), dict(draft=None)):
            with self.subTest(**kwargs), self.assertRaises(RuntimeError):
                self.scheduler(**kwargs)


if __name__ == "__main__":
    unittest.main()
