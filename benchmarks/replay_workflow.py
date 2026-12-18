"""从原 workflow 结果中重建一个合成样本。"""
from datetime import datetime
import json
from pathlib import Path
import secrets
import re

import workflow
import runner

KEYS = ("overdue_ids", "excess_minutes")


def load_case(a, cfg, row):
    for key in ("seed", "pages", "distractors", "workflow_max_tokens", "workflow_reps", "agents"):
        if type(cfg[key]) is not int:
            raise ValueError("配置有误 " + key)
        setattr(a, key, cfg[key])
    if cfg["tool_choice"] not in ("auto", "required"):
        raise ValueError("工具模式未知")
    a.tool_choice = cfg["tool_choice"]
    runner.plan(a)
    if not row or row.get("scenario") != "workflow" or row.get("wf_step") != "summary" or row.get("wf_turn") != a.pages+3:
        raise ValueError("没有找到该编号对应的最终汇总请求")
    sid = row["wf_session"]
    if (type(sid) is not int or not 1 <= sid <= a.agents*a.workflow_reps
            or row["wf_batch"] != 1 + (sid-1)//a.agents):
        raise ValueError("原始会话编号或批次不符")
    return a, row, workflow.make_case(a.seed, sid, a.pages, a.distractors)


def show_answer(case):
    limit = case.steps[-1].reply["limit_minutes"]
    latest = {}
    for step in case.steps:
        for item in step.reply.get("records", []):
            if item["queue"] != case.expected["queue"]:
                continue
            k = item["id"]
            if k not in latest or item["rev"] > latest[k]["rev"]:
                latest[k] = item
    ids, total = [], 0
    print(f"目标队列 {case.expected['queue']}，严格超过 {limit} 分钟才计超时")
    for k, item in sorted(latest.items()):
        minutes = item["minutes"]
        excess = max(0, minutes-limit) if item["state"] == "open" else 0
        if excess:
            ids.append(k)
            total += excess
        print(k, f"rev={item['rev']} {item['state']} {minutes} 分钟，计入 {excess} 分钟")
    if ids != case.expected["overdue_ids"] or total != case.expected["excess_minutes"]:
        raise ValueError("校验计算与原脚本标准答案不符")
    print("标准答案", json.dumps(case.expected, ensure_ascii=False))


class Replay(runner.Bench):
    observed = None

    def record(self, response, **tags):
        super().record(response, **tags)
        if tags["wf_step"] != "summary" or not response["output_complete"]:
            return
        try:
            obj = json.loads(response["content"], object_pairs_hook=workflow._object,
                             parse_constant=workflow._bad_constant)
        except (ValueError, RecursionError):
            return
        if isinstance(obj, dict):
            self.observed = {}
            ids, amount = obj.get("overdue_ids"), obj.get("excess_minutes")
            if isinstance(ids, list) and len(ids) <= 128 and all(
                    isinstance(x, str) and re.fullmatch(r"T[0-9]{3}-[0-9]{4}", x) for x in ids):
                self.observed["overdue_ids"] = ids
            if type(amount) is int:
                self.observed["excess_minutes"] = amount


def execute(a, row, case):
    batch, sid = row["wf_batch"], row["wf_session"]
    start = (batch-1)*a.agents+1
    owners = {ref:s for s in range(start,start+a.agents)
              for ref in workflow._refs(workflow.make_case(a.seed,s,a.pages,a.distractors))}
    a.agents = a.workflow_reps = 1
    a.run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_replay_s{sid}_" + secrets.token_hex(3)
    folder = Path(a.output_dir).expanduser()/a.run_id
    b = Replay(a, folder)
    b.scenario = "workflow"
    b.http.preflight()
    b.idle()
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    print("复测结果目录", folder)
    with b.window(f"replay-s{sid}"):
        outcome = workflow._session(b, batch, sid, case, owners)
    if b.observed is not None:
        for key in KEYS:
            value = json.dumps(b.observed[key], ensure_ascii=True) if key in b.observed else "缺失或格式异常"
            print(key, "标准", case.expected[key], "本次复测", value[:240])
    else:
        print("本次未获得完整、可解析的最终汇总。")
    result = dict(original_request=row["id"], seed=a.seed, pages=a.pages, distractors=a.distractors,
                  expected=case.expected, replay_fields=b.observed, session=outcome)
    (folder/"comparison.json").write_text(json.dumps(result, ensure_ascii=True, indent=2), encoding="utf-8")
    print("单会话复测通过" if outcome["passed"] else "未通过", outcome["triggers"], outcome.get("wrong_fields", []))
    return 0 if outcome["passed"] else 1
