"""从原 context 结果中重建一个合成样本。"""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import secrets

import context
import runner


def describe(r):
    keys = ("prompt_tokens", "completion_tokens", "max_tokens_requested", "finish_reason",
            "ttft_s", "first_reasoning_s", "first_content_s", "elapsed_s", "reasoning_chars",
            "content_chars", "triggers", "correct_fields")
    return {k: r.get(k) for k in keys}


def prepare(a, cfg, row, output):
    request = row["id"]
    target, rep, n = row["target_tokens"], row["rep"], row["distractor_rows"]
    if any(type(v) is not int for v in (target, rep, n, cfg["seed"], row["calibrated_tokens"])):
        raise ValueError("原样本参数格式无效")
    a.lengths, a.seed, a.output = [target], cfg["seed"], output
    a.first_token_timeout = max(900, float(cfg["first_token_timeout"]))
    a.request_timeout = max(2400, a.first_token_timeout+600, float(cfg["request_timeout"]))
    a.idle_timeout = cfg["idle_timeout"]
    runner.plan(a)
    seed = f"ledger-v1/{a.seed}/{target}/{rep}"
    if (row["sample_seed"] != seed or not 1 <= rep <= cfg["reps"] or target not in cfg["lengths"]
            or not 1 <= n <= target//4 or abs(target-row["calibrated_tokens"]) > context.TOLERANCE
            or row["calibrated_tokens"] + output > a.max_model_len):
        raise ValueError("原始样本参数不一致或超出上下文窗口")
    ledger = context.Ledger(seed, cfg["run_id"])
    messages = ledger.messages(n)
    print(f"原请求 #{request}，目标 {target}，样本 {rep}，干扰记录 {n}，本次输出上限 {output}")
    print("原始记录", json.dumps(describe(row), ensure_ascii=False))
    return a, row, messages, ledger.expected


def replay(a, old, messages, expected):
    a.run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_context_retry_" + secrets.token_hex(4)
    folder = Path(a.output_dir).expanduser()/a.run_id
    b = runner.Bench(a, folder)
    b.scenario = "context"
    b.http.preflight()
    b.idle()
    count = b.count(messages)
    if count != old["calibrated_tokens"]:
        raise ValueError(f"复原分词数 {count} 与原校准长度不同，未发起生成")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    b.log(f"复测目录 {folder}，仅复测一条，输入 {count} tokens，复用原前缀可能改变等待时间")
    matched = None
    with b.window(f"context-{old['target_tokens']}-r{old['rep']}-retry"):
        r = b.chat(messages, max_tokens=a.output, temperature=0,
                   extra={"response_format": {"type": "json_object"}})
        if not r["triggers"]:
            if (abs(r["prompt_tokens"] - old["target_tokens"]) > context.TOLERANCE
                    or r["prompt_tokens"] + a.output > a.max_model_len
                    or old.get("prompt_tokens") not in (None, r["prompt_tokens"])):
                r["triggers"].append("CONTEXT_LENGTH_MISMATCH")
            else:
                error, matched = context.score(r["content"], expected)
                if error:
                    r["triggers"].append(error)
        b.record(r, original_id=old["id"], correct_fields=matched, target_tokens=old["target_tokens"],
                 calibrated_tokens=count, rep=old["rep"], sample_seed=old["sample_seed"],
                 distractor_rows=old["distractor_rows"])
    new = describe(b.rows[0])
    result = dict(original_id=old["id"], original=describe(old), replay=new,
                  prompt_sha256=hashlib.sha256(messages[0]["content"].encode()).hexdigest(),
                  scored=matched is not None, passed=not r["triggers"])
    (folder/"comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("复测记录", json.dumps(new, ensure_ascii=False))
    print("未进入字段评分" if matched is None else f"匹配字段 {len(matched)}/{len(expected)}")
    return 0 if result["passed"] else 1
