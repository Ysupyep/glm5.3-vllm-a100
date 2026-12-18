"""GLM-5.3 长上下文核验。单请求串行，近 512K 档仅在隔离窗口运行。

按工单找批次，按批次找最高版本的复核记录，再按复核号核销。较低版本
故意排在后面。位置统计按记录在表中的相对次序分组，不声称是精确 token 偏移。
精确通过要求收到完整回答、长度档位准确、八项字段和值类型均正确且无多余字段。
"""
import hashlib
import json
import random
import sys


TITLE = "长上下文跨段关联与版本纠错"
TOLERANCE = 48
GROUPS = {
    "head": ("batch", "base"),
    "middle": ("version", "review", "added"),
    "tail": ("deduct", "stamp"),
    "calculation": ("net",),
}
FIELDS = tuple(field for group in GROUPS.values() for field in group)


def _lengths(value):
    return [int(x) for x in value.split(",")]


def configure(parser):
    parser.add_argument("--lengths", type=_lengths, default=[4096, 16384],
                        help="含模板的输入 token 档位，逗号分隔，默认 4096,16384，误差不超过 48")
    parser.add_argument("--reps", type=int, default=1, help="每档独立样本数，默认 1，最多 20")
    parser.add_argument("--output", type=int, default=1024, help="每次输出上限，默认 1024")


def validate(args):
    if not 1 <= args.reps <= 20 or not 128 <= args.output <= 16384:
        raise ValueError("每档样本数应为 1–20，输出预算应为 128–16384")
    if not 1 <= len(args.lengths) <= 12 or len(set(args.lengths)) != len(args.lengths):
        raise ValueError("--lengths 需要 1–12 个不同的输入长度")
    if any(n < 2048 or n + args.output > args.max_model_len for n in args.lengths):
        raise ValueError(f"输入至少 2048 tokens，输入加输出不能超过窗口 {args.max_model_len}")


class Ledger:
    """独立种子控制答案和干扰记录。run_id 只影响首行标签，减少跨运行前缀命中。"""

    def key(self):
        while True:
            value = f"{self.rng.randrange(10**8):08d}"
            if value not in self.used:
                self.used.add(value)
                return value

    def __init__(self, seed, run_id):
        rng = random.Random(seed)
        self.marker = hashlib.sha256(f"{run_id}/{seed}".encode()).hexdigest()[:12]
        self.used = set()
        self.rng = rng
        self.rows = []
        self.case = self.key()
        batch, review, stamp, old_review = (self.key() for _ in range(4))
        base, version = rng.randint(200, 900), rng.randint(3, 19)
        added, deduct = rng.randint(20, 49), rng.randint(1, 19)
        self.expected = dict(batch=batch, base=base, version=version, review=review,
                             added=added, deduct=deduct, stamp=stamp, net=base+added-deduct)
        self.anchors = [
            (rng.randint(6, 13), f"工单 {self.case} {batch} {base}"),
            (rng.randint(43, 56), f"复核 {batch} {version} {review} {added}"),
            (rng.randint(68, 76), f"复核 {batch} {version-1} {old_review} {added+17}"),
            (rng.randint(85, 91), f"核销 {review} {deduct} {stamp}"),
            (rng.randint(94, 97), f"核销 {old_review} {deduct+9} {self.key()}"),
        ]

    def messages(self, n):
        while len(self.rows) < n:
            case, batch, review, stamp = (self.key() for _ in range(4))
            version = self.rng.randint(3, 19)
            # 同样的表结构、编号和数字分布，避免仅靠辨认唯一格式找到答案。
            self.rows.extend((
                f"工单 {case} {batch} {self.rng.randint(200,900)}",
                f"复核 {batch} {version} {review} {self.rng.randint(20,70)}",
                f"核销 {review} {self.rng.randint(1,29)} {stamp}",
            ))
            # 干扰批次也有历史版本，无法凭批次号重复出现定位目标。
            if self.rng.random() < 0.45:
                old = self.key()
                self.rows.extend((
                    f"复核 {batch} {version-1} {old} {self.rng.randint(20,70)}",
                    f"核销 {old} {self.rng.randint(1,29)} {self.key()}",
                ))
        # 将干扰链的三张表交错分布，避免连续三行就能识别干扰项。
        rows = self.rows[:n]
        random.Random(self.case).shuffle(rows)
        for pos, line in reversed(self.anchors):
            rows.insert(n * pos // 100, line)
        text = (
            f"模拟账本 {self.marker}。目标工单 {self.case}。以下为三类记录，列以空格分隔。\n"
            "工单 工单号 批次号 基数\n复核 批次号 版本号 复核号 新增数\n核销 复核号 扣减数 校验码\n"
            "记录顺序任意。同批次只采用版本号最大的复核记录，并仅按该复核号查核销。\n"
            "账本开始\n" + "\n".join(rows) +
            f"\n账本结束。请结算工单 {self.case}，同一批次取版本号最大者，不能按出现顺序取最后一条。"
            "只输出一个 JSON 对象。batch 为批次号，review 为复核号，stamp 为校验码，"
            "这三项均为保留前导零的八位字符串。其余五项为整数，base 为基数，version 为版本号，"
            "added 为新增数，deduct 为扣减数，net 为 base + added - deduct。禁止额外字段。"
        )
        return [{"role": "user", "content": text}]


def calibrate(b, ledger, target):
    """基于完整聊天模板计数，先小样本估算密度，再用实测值校准。"""
    limit = b.args.max_model_len - b.args.output
    goal = min(target, limit - 16)
    base = b.count(ledger.messages(0))
    if type(base) is not int or not 0 < base < goal:
        raise ValueError("无法校准账本基础长度，检查 /tokenize 结果")
    n = min(96, max(8, (goal - base) // 24))
    for attempt in range(1, 8):
        b.checkpoint()
        messages = ledger.messages(n)
        actual = b.count(messages)
        if type(actual) is not int or actual <= base:
            raise ValueError("账本分词结果异常，请确认 /tokenize 处理了完整 messages")
        if abs(target - actual) <= TOLERANCE and actual <= limit:
            return messages, actual, n, attempt + 1
        # 接近窗口上限时先留余量，降低首次外推跨界的风险。
        aim = min(goal, int(limit * 0.97)) if attempt == 1 else goal
        estimate = round((aim - base) * n / (actual - base))
        n = estimate if estimate != n else n + (1 if actual < goal else -1)
        if not 1 <= n <= target // 4:
            break
    raise ValueError(f"输入长度校准失败，目标 {target}，末次计数 {actual}，未发送推理请求")


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def score(content, expected):
    try:
        answer = json.loads(content, object_pairs_hook=_unique_object)
        if not isinstance(answer, dict):
            raise ValueError("object expected")
    except (ValueError, TypeError, RecursionError):
        return "CONTEXT_BAD_JSON", []
    matched = [k for k in FIELDS if type(answer.get(k)) is type(expected[k])
               and answer[k] == expected[k]]
    if set(answer) != set(expected):
        return "CONTEXT_SCHEMA", matched
    return (None if len(matched) == len(FIELDS) else "CONTEXT_WRONG_VALUE"), matched


def run(b):
    args = b.args
    levels = []
    for length in args.lengths:
        b.checkpoint()
        field_hits = dict.fromkeys(FIELDS, 0)
        group_hits = dict.fromkeys(GROUPS, 0)
        passed = scored = 0
        interrupted = False
        for rep in range(1, args.reps + 1):
            b.checkpoint()
            seed = f"ledger-v1/{args.seed}/{length}/{rep}"
            ledger = Ledger(seed, args.run_id)
            b.log(f"目标 {length}，样本 {rep}/{args.reps}，校准输入长度")
            messages, calibrated, rows, calls = calibrate(b, ledger, length)
            b.checkpoint()
            b.log(f"实测输入 {calibrated} tokens，干扰记录 {rows} 条，开始跨段核验")
            with b.window(f"context-{length}-r{rep}"):
                r = b.chat(messages, max_tokens=args.output,
                           extra={"response_format": {"type": "json_object"}}, temperature=0)
                matched = []
                was_scored = False
                interrupted = any(t.startswith(("HTTP_", "CONNECTION_", "CONNECT_", "STREAM_"))
                                  or t in ("REQUEST_TIMEOUT", "FIRST_TOKEN_TIMEOUT") for t in r["triggers"])
                if not r["triggers"]:
                    prompt = r.get("prompt_tokens")
                    if (type(prompt) is not int or abs(prompt-length) > TOLERANCE
                            or prompt+args.output > args.max_model_len):
                        r["triggers"].append("CONTEXT_LENGTH_MISMATCH")
                    else:
                        scored += 1
                        was_scored = True
                        failure, matched = score(r["content"], ledger.expected)
                        if failure:
                            r["triggers"].append(failure)
                for key in matched:
                    field_hits[key] += 1
                for group, keys in GROUPS.items():
                    group_hits[group] += int(all(k in matched for k in keys))
                passed += int(not r["triggers"])
                b.record(r, target_tokens=length, calibrated_tokens=calibrated, rep=rep,
                         distractor_rows=rows, tokenize_calls=calls, scored=was_scored, correct_fields=matched,
                         sample_seed=seed, position_percent=[p for p, _ in ledger.anchors])
            outcome = f"字段命中 {len(matched)}/{len(FIELDS)}" if was_scored else "未进入字段评分"
            b.log(f"输入档 {length} 样本 {rep} {outcome}")
            if interrupted:
                b.log("请求超时或服务异常，停止后续长文测试。")
                break
        levels.append(dict(target_tokens=length, requests=rep, scored=scored,
                           passed=passed, exact_rate=passed/rep, field_hits=field_hits,
                           group_hits=group_hits))
        b.log(f"{length} tokens 完整通过 {passed}/{rep}，分组全对数 {group_hits}")
        if interrupted:
            break
    return {"levels": levels, "groups": GROUPS, "length_tolerance": TOLERANCE,
            "scope": "字段和分组按所有请求计数，传输及长度异常计 0。位置按干扰行比例近似。"}


if __name__ == "__main__":
    from runner import main
    raise SystemExit(main(["context", *sys.argv[1:]]))
