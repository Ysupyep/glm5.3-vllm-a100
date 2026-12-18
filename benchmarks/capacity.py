"""闭环并发曲线。固定输出长度测吞吐，混合任务另验答案。"""
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

TITLE = "并发与持续负载"


def configure(p):
    p.add_argument("--mode", choices=["fixed", "mixed"], default="fixed",
                   help="fixed 强制生成相同数量的 Token，mixed 混合两种输入长度并核对业务 JSON")
    p.add_argument("--levels", type=lambda v: [int(n) for n in v.split(",")], default=[1, 2, 4],
                   help="递增并发档，最高 32")
    p.add_argument("--input", type=int, default=1024, help="基础输入目标（含模板）")
    p.add_argument("--out", type=int, default=None, help="fixed 默认固定 256，mixed 默认上限 1024")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--waves", type=int, default=2, help="每个并发槽连续服务多少次，默认 2")
    choice.add_argument("--seconds", type=int, help="每档持续提交秒数，计时结束等待在途请求")
    p.add_argument("--warmup", type=int, default=1, help="预热请求数，不计入正式对比")
    p.add_argument("--slo-ttft", type=float, default=0, help="首增量目标秒数，0 关闭")
    p.add_argument("--slo-total", type=float, default=0, help="单请求端到端目标秒数，0 关闭")


def validate(a):
    if not a.levels or sorted(set(a.levels)) != a.levels or not 1 <= min(a.levels) <= max(a.levels) <= 32:
        raise ValueError("--levels 需要 1–32 范围内严格递增的整数")
    if a.out is None:
        a.out = 256 if a.mode == "fixed" else 1024
    if not 512 <= a.input <= 32768 or not 16 <= a.out <= 16384:
        raise ValueError("请使用 512–32768 输入和 16–16384 输出")
    if not 0 <= a.warmup <= 8 or not 1 <= a.waves <= 100:
        raise ValueError("预热 0–8 次，每槽 1–100 次")
    if a.seconds is not None and not 1 <= a.seconds <= 86400:
        raise ValueError("--seconds 每档应在 1 秒到 24 小时内")
    if not 0 <= a.slo_ttft <= 86400 or not 0 <= a.slo_total <= 86400:
        raise ValueError("时延目标须为非负有限秒数，上限 86400")
    if a.input * (4 if a.mode == "mixed" else 1) + a.out + 256 > a.max_model_len:
        raise ValueError("测试超出服务窗口")


def build(a, level, index, lines):
    # 固定宽度数字可降低同量级提示词的分词波动。只随机化早期前缀，保留同一编号的答案。
    tag = hashlib.sha256(f"{a.run_id}/{level}/{index}".encode()).hexdigest()
    serial = 10**14 + int(tag[:14], 16) % (9 * 10**14)
    key = (a.seed + 17 * index) % 10000
    left, right, remove = 20 + key % 60, 11 + key % 37, 10 + key % 10
    rows = "".join(f"第{i:05d}组 机器抽取 {10000 + (i * 97 + key) % 89000} 条 待复核\n" for i in range(lines))
    text = f"交接编号 {serial}。以下是模拟的监测资料。\n{rows}"
    if a.mode == "fixed":
        text += ("撰写一份详细的质检改进报告，结合记录逐项分析潜在误报、处理顺序、"
                 "采样策略、验证方法及责任分工，充分展开，每个主题都提供具体例子。")
        expected = None
    else:
        text += (f"上面的初筛数不用参与汇总。最终甲组签收 {left} 条，乙组签收 {right} 条，"
                 f"两组重复 {remove} 条。只给一个 JSON 对象，仅含 unique 字段，"
                 "其值为两组合并去重后的整数条数。")
        expected = left + right - remove
    return [{"role": "user", "content": text}], expected


def calibrate(b, target):
    a = b.args
    n = max(target // 20, 1)
    for _ in range(7):
        b.checkpoint()
        count = b.count(build(a, 0, 0, n)[0])
        if abs(count - target) <= max(32, target * 0.02):
            return n
        n = max(1, min(target // 4, round(n * target / count)))
    raise ValueError(f"无法校准 {target} tokens，末次实测 {count}")


def check_answer(text, expected):
    try:
        obj = json.loads(text, object_pairs_hook=lambda pairs: pairs)
        # 单独核对顶层类型和重复键。
        return (text.strip().startswith("{") and len(obj) == 1 and obj[0][0] == "unique"
                and type(obj[0][1]) is int and obj[0][1] == expected)
    except (ValueError, TypeError, IndexError, RecursionError):
        return False


def exercise(b, level, rows):
    a = b.args
    begin = time.monotonic()
    deadline = begin + a.seconds if a.seconds and level else None
    lock = threading.Lock()
    stop = threading.Event()
    issued = 0
    workers = level or 1

    def slot():
        nonlocal issued
        used = 0
        while deadline is not None or used < (a.waves if level else a.warmup):
            with lock:
                if stop.is_set() or b.cancelled() or (deadline is not None and time.monotonic() >= deadline):
                    return
                i = issued
                issued += 1
            used += 1
            target = a.input * (4 if a.mode == "mixed" and i % 4 == 1 else 1)
            messages, expected = build(a, level, i, rows[target])
            fixed = a.mode == "fixed"
            r = b.chat(messages, max_tokens=a.out, fixed=fixed,
                       extra=None if fixed else {"response_format":{"type":"json_object"}})
            if not r["triggers"]:
                if abs(r["prompt_tokens"] - target) > max(48, target * .05):
                    r["triggers"].append("CAPACITY_INPUT_MISMATCH")
                if not fixed and not check_answer(r["content"], expected):
                    r["triggers"].append("CAPACITY_WRONG_TOTAL")
            if r["triggers"]:
                stop.set()
            b.record(r, capacity=level, mode=a.mode, target_tokens=target, index=i, warmup=not level)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(slot) for _ in range(workers)]
        for job in jobs:
            job.result()
    return not stop.is_set() and not b.cancelled() and issued > 0


def run(b):
    a = b.args
    targets = [a.input] if a.mode == "fixed" else [a.input, a.input * 4]
    rows = {n: calibrate(b, n) for n in targets}
    out = {"mode": a.mode, "completed_levels": [], "input_rows": rows, "passed": True}
    b.log(f"闭环并发 {a.levels}，模式 {a.mode}，输入目标 {targets}，输出预算 {a.out}")
    for level in ([0] if a.warmup else []) + a.levels:
        b.checkpoint()
        label = f"{a.mode}-c{level}" if level else "warmup"
        with b.window(label):
            valid = exercise(b, level, rows)
        if not valid:
            out.update(passed=False, first_failed_phase=label)
            b.log("本阶段存在异常，停止增加负载。")
            break
        if level:
            out["completed_levels"].append(level)
    return out


if __name__ == "__main__":
    import sys
    from runner import main
    raise SystemExit(main(["capacity", *sys.argv[1:]]))
