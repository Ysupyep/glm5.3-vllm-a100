"""vLLM 0.31.0 synchronous PP4 decode cadence for GLM-5.3, V2 and MTP2.

See https://github.com/vllm-project/vllm/issues/52071 and PR 52179.
The 0.31.0 base scheduler checks the fence but only AsyncScheduler sets it.
"""
from vllm.v1.core.sched.scheduler import Scheduler


class Glm53PPScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        spec = self.vllm_config.speculative_config
        if not (
            self.use_pp and self.use_v2_model_runner
            and self.parallel_config.pipeline_parallel_size == 4
            and self.scheduler_config.async_scheduling is False
            and spec is not None and spec.num_speculative_tokens == 2
        ):
            raise RuntimeError("GLM-5.3 PP requires V2, PP4, sync scheduling and 2 draft tokens")
        print("GLM53 PP scheduler active (v0.31.0, PP4, sync, 2 draft tokens)", flush=True)

    def _update_after_schedule(self, scheduler_output):
        # Upstream owns in-flight token accounting, block fences, structured
        # output and the *updated* prefill flags. Do this exactly once.
        super()._update_after_schedule(scheduler_output)
        eligible = self.current_step + self.parallel_config.pipeline_parallel_size
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            # Intermediate prefill chunks do not depend on sampled-token relay.
            if not request.is_prefill_chunk:
                request.next_decode_eligible_step = max(
                    eligible, request.next_decode_eligible_step
                )
