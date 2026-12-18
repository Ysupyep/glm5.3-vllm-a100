"""对照相同输入长度下，复用前缀与换新前缀的首增量延迟。

每组 3 次串行生成。校准请求单独发往 /tokenize，不计入生成阶段。
不清缓存，不要求服务暴露 cached_tokens，也不把延迟下降视为命中证明。
"""
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter


TITLE = "同长度前缀缓存对照"


def configure(parser):
    parser.add_argument("--prefix-tokens", type=int, default=4096,
                        help="含聊天模板的输入目标，1024–131072，按整条记录校准")
    parser.add_argument("--pairs", type=int, default=2,
                        help="1–12 组，每组 3 次生成，建议用偶数组平衡测试顺序")
    parser.add_argument("--prefix-output", type=int, default=512,
                        help="每次输出上限 64–4096，包含思考消耗")


def _tolerance(target):
    return max(32, round(target * 0.005))


def validate(args):
    if not 1024 <= args.prefix_tokens <= 131072:
        raise ValueError("--prefix-tokens 应在 1024–131072 之间")
    if not 1 <= args.pairs <= 12:
        raise ValueError("--pairs 应在 1–12 之间")
    if not 64 <= args.prefix_output <= 4096:
        raise ValueError("--prefix-output 应在 64–4096 之间")
    if (args.prefix_tokens + _tolerance(args.prefix_tokens) + args.prefix_output
            > args.max_model_len):
        raise ValueError("前缀、校准余量和输出上限之和超过模型窗口")


def _nonce(args, group, control):
    # 首位必然不同，且后续数字随本轮运行变化。不同角色的数字位数固定。
    token = f"{args.run_id}|{args.seed}|{group}|{control}".encode()
    serial = int.from_bytes(hashlib.sha256(token).digest()[:8], "big") % 10**17
    return ("8" if control else "3") + f"{serial:017d}"


def _prepare(b, group):
    """用实际聊天模板校准。两次待比较的请求只改变开头的批次编号。"""
    args = b.args
    target = args.prefix_tokens
    rng = random.Random(args.seed + 7919 * group)
    counts = rng.sample(range(10, 91), 2)
    tickets = rng.sample(range(100000, 999999), 2)
    answers = [{"ticket": f"QC-{tickets[n]}", "confirmed": counts[n]} for n in (0, 1)]
    rows = []
    topics = ("标题不符", "字幕缺失", "语音中断", "画面错位", "重复播出")
    prefix = _nonce(args, group, False)

    def build(n, role, nonce=prefix):
        while len(rows) < n:
            i = len(rows)
            rows.append(
                f"{i+1:05d} | 频道{rng.randint(1, 90):02d} | "
                f"{rng.randrange(24):02d}:{rng.randrange(60):02d} | "
                f"{rng.choice(topics)} | 待核 {rng.randint(1, 99):02d} 项\n"
            )
        text = (
            f"批次 {nonce}\n"
            "这是节目质检交接表。下列流水为机器初筛，人工复核结果以文末的签收单为准。\n"
            "序号 | 栏目 | 时刻 | 线索 | 初筛数量\n" + "".join(rows[:n])
            + "\n人工复核签收单\n"
            + f"甲组 工单 QC-{tickets[0]}，已确认 {counts[0]} 项，仍待核 04 项。\n"
            + f"乙组 工单 QC-{tickets[1]}，已确认 {counts[1]} 项，仍待核 07 项。\n"
            + "只返回一个 JSON 对象，ticket 是含 QC- 的完整工单号，confirmed 是已确认数的整数。"
            + f"本次只查{'甲' if role == 'prime' else '乙'}组。"
        )
        return [{"role": "user", "content": text}]

    n = max(1, target // 32)
    tolerance = _tolerance(target)
    for _ in range(7):
        b.checkpoint()
        reuse = build(n, "reuse")
        tokens = b.count(reuse)
        if tokens <= 0:
            raise ValueError("/tokenize 返回无效输入长度")
        if abs(tokens - target) <= tolerance:
            break
        n = min(target, max(1, round(n * target / tokens)))
    else:
        raise ValueError(f"前缀长度未校准，目标 {target}，实测 {tokens}。未发起本组推理。")
    messages = {"prime": build(n, "prime"), "reuse": reuse}
    b.checkpoint()
    sizes = {"reuse": tokens, "prime": b.count(messages["prime"])}
    # Some tokenizers encode equally long decimal identifiers into different
    # token counts. Only change the control nonce when matching input lengths.
    for trial in range(1, 4):
        b.checkpoint()
        messages["control"] = build(n, "control", _nonce(args, group, trial))
        sizes["control"] = b.count(messages["control"])
        if sizes["control"] == tokens:
            break
    else:
        raise ValueError(f"两个前缀的分词长度不同，停止以免误判。{sizes}")
    if any(abs(size - target) > tolerance or size + args.prefix_output > args.max_model_len
           for size in sizes.values()):
        raise ValueError(f"分词数偏离目标或超出窗口。{sizes}")
    return messages, sizes, {"prime": answers[0], "reuse": answers[1], "control": answers[1]}


def _unique_object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("JSON 键重复")
    return obj


def _check(r, expected, args, paired_size=None):
    if r["triggers"]:
        return
    if not r.get("done") or r.get("finish_reason") != "stop" or r.get("tool_calls"):
        r["triggers"].append("PREFIX_INCOMPLETE")
    try:
        value = json.loads(r.get("content", ""), object_pairs_hook=_unique_object)
    except (TypeError, ValueError, RecursionError):
        value = None
    if not isinstance(value, dict) or value != expected or type(value["confirmed"]) is not int:
        r["triggers"].append("PREFIX_WRONG_ANSWER")
    count = r.get("prompt_tokens")
    if (type(count) is not int or abs(count - args.prefix_tokens) > _tolerance(args.prefix_tokens)
            or (paired_size is not None and count != paired_size)):
        r["triggers"].append("PREFIX_LENGTH_MISMATCH")
    if not r.get("ttft_s") or not math.isfinite(r["ttft_s"]) or r["ttft_s"] <= 0:
        r["triggers"].append("PREFIX_INVALID_TTFT")


def _cached(r):
    n = r.get("cached_tokens")
    size = r.get("prompt_tokens")
    return n if type(n) is int and type(size) is int and 0 <= n <= size else None


def _compare(group, rows):
    report = {
        "group": group,
        "order": list(rows),
        "ttft_s": {role: r.get("ttft_s") for role, r in rows.items()},
        "cached_tokens": {role: _cached(r) for role, r in rows.items()},
        "prompt_tokens": {role: r.get("prompt_tokens") for role, r in rows.items()},
        "valid": len(rows) == 3 and not any(r["triggers"] for r in rows.values()),
    }
    if not report["valid"]:
        report["evidence"] = "excluded"
        return report
    a, b = report["ttft_s"]["control"], report["ttft_s"]["reuse"]
    report["ttft_saved_s"] = a - b
    report["ttft_reduction_pct"] = 100 * (a - b) / a
    control = report["cached_tokens"]["control"]
    reuse = report["cached_tokens"]["reuse"]
    if control is None or reuse is None:
        report["evidence"] = "unknown"
    else:
        report["cached_tokens_delta"] = reuse - control
        report["evidence"] = "more_cached" if reuse > control else "no_advantage"
    return report


def run(b):
    args = b.args
    validate(args)
    reports = []
    for group in range(1, args.pairs + 1):
        b.checkpoint()
        b.log(f"前缀组 {group}/{args.pairs} 校准至约 {args.prefix_tokens} tokens")
        messages, sizes, answers = _prepare(b, group)
        order = ("reuse", "control") if group % 2 else ("control", "reuse")
        rows = {}
        with b.window(f"prefix-{group}"):
            for role in ("prime", *order):
                b.checkpoint()
                r = b.chat(messages[role], max_tokens=args.prefix_output, temperature=0,
                           extra={"response_format": {"type": "json_object"}})
                previous = rows.get(order[0]) if role == order[1] else None
                paired_size = previous.get("prompt_tokens") if previous else None
                _check(r, answers[role], args, paired_size)
                b.record(r, pair=group, prefix_role=role, calibrated_tokens=sizes[role])
                rows[role] = r
                if r["triggers"]:
                    break
        report = _compare(group, rows)
        reports.append(report)
        if not report["valid"]:
            b.log("前缀组校验失败，排除该组并停止后续请求。")
            break
        latency = report["ttft_s"]
        b.log(f"第 {group} 组 新前缀 {latency['control']:.3f}s，复用 {latency['reuse']:.3f}s，"
              f"首增量缩短 {report['ttft_reduction_pct']:.1f}% · "
              + {"unknown": "缺少逐请求缓存明细，只有延迟对照",
                 "more_cached": "复用组缓存命中 Token 更多",
                 "no_advantage": "复用组未观察到更多缓存命中 Token"}[report["evidence"]])
    valid = [r for r in reports if r["valid"]]
    result = {
        "planned_pairs": args.pairs,
        "valid_pairs": len(valid),
        "evidence_counts": dict(Counter(r["evidence"] for r in reports)),
        "pairs": reports,
        "scope": "每对单独计算 (新前缀TTFT - 复用TTFT) / 新前缀TTFT。未清空服务缓存，延迟差可能受排队和预热影响。",
    }
    for key in ("ttft_saved_s", "ttft_reduction_pct"):
        result["median_" + key] = statistics.median(row[key] for row in valid) if valid else None
    if valid:
        b.log(f"有效前缀对照 {len(valid)}/{args.pairs}，首增量节省中位数 "
              f"{result['median_ttft_saved_s']:.3f}s，降幅中位数 "
              f"{result['median_ttft_reduction_pct']:.1f}%。负值表示复用组更慢。")
    return result


if __name__ == "__main__":
    from runner import main
    raise SystemExit(main(["prefix", *sys.argv[1:]]))
