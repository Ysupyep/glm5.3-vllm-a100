"""多会话工单核查。所有工单、游标、规则和工具返回值均由本机生成。

每个会话发送 pages + 3 次推理请求，前 pages + 2 次验证工具，最后一次
验证结构化回答。所有工具只读，绝不按模型生成的名称执行任何函数或命令。
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import random
import time


TITLE = "多会话工单核查与工具调用"


def configure(parser):
    parser.add_argument("--agents", type=int, default=1, help="每批并行会话数，1–32")
    parser.add_argument("--workflow-reps", type=int, default=1,
                        help="独立批次，1–16，每批使用不同工单")
    parser.add_argument("--pages", type=int, default=2, help="每会话查询的页数，1–8")
    parser.add_argument("--distractors", type=int, default=3,
                        help="每页额外插入的其他队列工单数，0–64")
    parser.add_argument("--tool-choice", default="auto", choices=("auto", "required"),
                        help="仅影响工具轮，末轮固定为 JSON 汇总")
    parser.add_argument("--workflow-max-tokens", type=int, default=2048,
                        help="每轮输出上限，128–16384，含思考")


def validate(args):
    for field, lo, hi in (("agents", 1, 32), ("workflow_reps", 1, 16),
                          ("pages", 1, 8), ("distractors", 0, 64),
                          ("workflow_max_tokens", 128, 16384)):
        if not lo <= getattr(args, field) <= hi:
            raise ValueError(f"--{field.replace('_', '-')} 应为 {lo} 至 {hi}")
    if args.workflow_max_tokens >= args.max_model_len:
        raise ValueError("单轮输出上限必须小于上下文窗口")


def _tool(name, description, **args):
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": {
            "type": "object", "additionalProperties": False,
            "properties": {k: {"type": "string", "description": v} for k, v in args.items()},
            "required": list(args),
        },
    }}


TOOLS = [
    _tool("lookup_batch", "查询任务所属的工单批次和首页游标。", job_id="用户指定的任务编号"),
    _tool("read_page", "用上一结果中的游标查询一页工单。", batch_id="查询得到的批次编号",
          cursor="上一结果的 next_cursor 原值"),
    _tool("lookup_policy", "查完所有工单后，凭末页回执查询目标队列的超时规则。",
          queue="批次指定的目标队列", receipt="末页的 receipt 原值"),
]

SYSTEM = (
    "你负责核查模拟工单。只处理本次任务，严格执行以下步骤，每次只调用一个工具。"
    "先用 lookup_batch 取得批次、目标队列和首页游标。随后使用 read_page，"
    "每次传入原批次编号和最近一次返回的 next_cursor，直到 next_cursor 为 null。"
    "最后调用 lookup_policy，使用目标队列和末页回执。不要猜测参数或提前总结。"
)
FINAL = (
    "现已查完。只输出一个 JSON 对象，字段必须恰好为 job_id、queue、policy_id、"
    "open_count、overdue_ids、excess_minutes。先筛选批次的目标队列，再按工单 id "
    "仅保留 rev 最大的记录。open_count 是其中 state 为 open 的数量。"
    "只对这些 open 工单判断超时，minutes 严格大于 limit_minutes 才算超时。"
    "overdue_ids 是所有超时工单 id 按字符串升序排列的数组。"
    "excess_minutes 为所有超时工单的 minutes 减去各自上限后的总和。"
    "编号和队列是字符串，两个数值字段必须是整数。"
)


@dataclass
class Step:
    name: str
    args: dict
    reply: dict


@dataclass
class Case:
    job_id: str
    steps: list
    expected: dict


def _answer(job_id, queue, pages, policy):
    latest = {}
    for page in pages:
        for row in page:
            if row["queue"] != queue:
                continue
            key = row["id"]
            if key not in latest or row["rev"] > latest[key]["rev"]:
                latest[key] = row
    active = {k: row["minutes"] for k, row in latest.items() if row["state"] == "open"}
    limit = policy["limit_minutes"]
    late = sorted(k for k, t in active.items() if t > limit)
    return {"job_id": job_id, "queue": queue, "policy_id": policy["policy_id"],
            "open_count": len(active), "overdue_ids": late,
            "excess_minutes": sum(active[k] - limit for k in late)}


def make_case(seed, session, pages, distractors):
    rng = random.Random(f"workflow:{seed}:{session}")

    def ref(tag):
        return f"{tag}{session:03d}-{rng.getrandbits(24):06X}"

    job_id, batch, receipt = ref("J"), ref("B"), ref("R")
    cursors = [ref(f"C{p + 1}") for p in range(pages)] + [None]
    queue, other = rng.sample(["北区", "南区", "东区", "西区"], 2)
    limit = rng.choice([15, 30, 45, 60])
    policy = {"policy_id": ref("P"), "limit_minutes": limit}
    steps = [Step("lookup_batch", {"job_id": job_id},
                  {"queue": queue, "batch_id": batch, "next_cursor": cursors[0]})]
    rows = [[] for _ in range(pages)]

    def put(page, k, minutes, rev=1, state="open", team=queue):
        rows[page].append({"id": f"T{session:03d}-{k:04d}", "queue": team,
                           "minutes": minutes, "rev": rev, "state": state})

    # 有效记录、过期版本、已关闭、恰好到期及不相关队列，避免简单照抄。
    put(0, 1, limit + 48)
    put(-1, 1, limit + 49, rev=2, state="closed")
    put(0, 2, limit + rng.randint(1, 24), rev=3)
    put(-1, 2, limit - 2, rev=2)
    put(-1, 3, limit)
    for p in range(pages):
        put(p, 4 + p, limit + rng.randint(-10, 23))
        for j in range(distractors):
            put(p, 100 + p * 100 + j, rng.randint(1, 180), team=other)
        rng.shuffle(rows[p])
        reply = {"records": rows[p], "next_cursor": cursors[p + 1]}
        if reply["next_cursor"] is None:
            reply["receipt"] = receipt
        steps.append(Step("read_page", {"batch_id": batch, "cursor": cursors[p]}, reply))
    steps.append(Step("lookup_policy", {"queue": queue, "receipt": receipt}, policy))
    return Case(job_id, steps, _answer(job_id, queue, rows, policy))


def _refs(case):
    yield case.job_id
    yield case.expected["policy_id"]
    for step in case.steps:
        for name, value in step.args.items():
            if name != "queue":
                yield value
        for row in step.reply.get("records", []):
            yield row["id"]


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 中有重复键")
    return obj


def _bad_constant(_):
    raise ValueError("非法 JSON 常量")


def _check_object(raw, expected, owners, sid, final):
    """只记录错误字段名，不把模型正文、工具参数或思考写入报告。"""
    try:
        actual = json.loads(raw, object_pairs_hook=_object, parse_constant=_bad_constant)
    except (ValueError, TypeError, RecursionError):
        return ["WF_BAD_JSON" if final else "WF_BAD_ARGUMENT_JSON"], []
    if not isinstance(actual, dict):
        return ["WF_WRONG_OBJECT_TYPE"], []
    wrong = [k for k, v in expected.items()
             if type(actual.get(k)) is not type(v) or actual[k] != v]
    if actual.keys() - expected.keys():
        wrong.append("extra_keys")
    if not wrong:
        return [], []
    errors = ["WF_WRONG_SUMMARY" if final else "WF_WRONG_ARGUMENTS"]
    for v in actual.values():
        values = v if isinstance(v, list) else [v]
        if any(isinstance(s, str) and owners.get(s, sid) != sid for s in values):
            errors.append("WF_FOREIGN_REFERENCE")
            break
    return errors, wrong


def _check(r, step, case, owners, sid):
    calls = r.get("tool_calls") or []
    if step is None:
        if calls or r.get("finish_reason") != "stop":
            return ["WF_EXPECTED_FINAL"], []
        return _check_object(r.get("content"), case.expected, owners, sid, True)
    if not isinstance(calls, list) or len(calls) != 1:
        return ["WF_TOOL_COUNT"], []
    tc = calls[0]
    if (r.get("finish_reason") != "tool_calls" or not isinstance(tc, dict)
            or tc.get("type") != "function" or not isinstance(tc.get("id"), str)
            or not tc["id"].strip()):
        return ["WF_TOOL_FORMAT"], []
    fn = tc.get("function")
    if not isinstance(fn, dict) or fn.get("name") != step.name:
        return ["WF_TOOL_ORDER"], []
    return _check_object(fn.get("arguments"), step.args, owners, sid, False)


def _session(b, batch, sid, case, owners):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"请按流程核查任务 {case.job_id}，汇总超时工单。"}]
    started = time.monotonic()
    result = {"session": sid, "batch": batch, "passed": False, "valid_tool_turns": 0,
              "requests": 0, "prompt_max": 0, "triggers": []}
    for turn, step in enumerate([*case.steps, None], 1):
        if b.cancelled():
            result["triggers"] = ["WF_CANCELLED"]
            break
        stage = step.name if step else "summary"
        options = {"tools": TOOLS, "tool_choice": b.args.tool_choice} if step else {
            "extra": {"response_format": {"type": "json_object"}}}
        if not step:
            messages.append({"role": "user", "content": FINAL})
        r = b.chat(messages, max_tokens=b.args.workflow_max_tokens, temperature=0, **options)
        result["requests"] += 1
        result["prompt_max"] = max(result["prompt_max"], r.get("prompt_tokens") or 0)
        wrong = []
        if not r["triggers"]:
            errors, wrong = _check(r, step, case, owners, sid)
            r["triggers"].extend(errors)
        b.record(r, wf_session=sid, wf_batch=batch, wf_turn=turn, wf_step=stage,
                 wf_wrong_fields=wrong)
        if r["triggers"]:
            result.update(failed_turn=turn, failed_stage=stage, triggers=list(r["triggers"]),
                          wrong_fields=wrong)
            break
        if step is None:
            result["passed"] = True
            break
        result["valid_tool_turns"] += 1
        tc = r["tool_calls"][0]
        messages.append({"role": "assistant", "content": r.get("content") or "",
                         "tool_calls": [{"id": tc["id"], "type": "function",
                                         "function": {"name": step.name,
                                                      "arguments": tc["function"]["arguments"]}}]})
        messages.append({"role": "tool", "tool_call_id": tc["id"],
                         "content": json.dumps(step.reply, ensure_ascii=False, separators=(",", ":"))})
    result["session_s"] = round(time.monotonic() - started, 4)
    return result


def run(b):
    cfg = b.args
    sessions = []
    planned = cfg.agents * cfg.workflow_reps
    b.log(f"共 {planned} 个模拟会话，每批并行 {cfg.agents} 个，"
          f"每会话最多 {cfg.pages + 3} 次请求，工具模式 {cfg.tool_choice}")
    for batch in range(1, cfg.workflow_reps + 1):
        b.checkpoint()
        first = (batch - 1) * cfg.agents + 1
        cases = {sid: make_case(cfg.seed, sid, cfg.pages, cfg.distractors)
                 for sid in range(first, first + cfg.agents)}
        owners = {ref: sid for sid, case in cases.items() for ref in _refs(case)}
        with b.window(f"workflow-batch-{batch}"):
            with ThreadPoolExecutor(max_workers=cfg.agents) as pool:
                jobs = [pool.submit(_session, b, batch, sid, case, owners)
                        for sid, case in cases.items()]
                current = [job.result() for job in jobs]
        sessions.extend(current)
        passed = sum(s["passed"] for s in current)
        b.log(f"第 {batch} 批完整会话通过 {passed}/{cfg.agents}")
        if passed < cfg.agents:
            b.log("本批有失败，保留已完成记录，停止后续批次。")
            break
    passed = sum(s["passed"] for s in sessions)
    return {"planned_sessions": planned, "sessions_passed": passed,
            "sessions_not_started": planned - len(sessions),
            "passed": passed == planned, "tool_choice": cfg.tool_choice,
            "failures": dict(Counter(t for s in sessions for t in s["triggers"])),
            "sessions": sessions}


if __name__ == "__main__":
    import sys
    from runner import main
    raise SystemExit(main(["workflow", *sys.argv[1:]]))
