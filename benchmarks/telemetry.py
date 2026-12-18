"""vLLM 0.31 counters are scoped to the endpoint, not the testing client."""
import math
import re
import threading
import time
from collections import defaultdict
from transport import stamp

ROUNDS = "spec_decode_num_drafts"
DRAFT = "spec_decode_num_draft_tokens"
ACCEPT = "spec_decode_num_accepted_tokens"
POS = ACCEPT + "_per_pos"
GAUGE = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")
KEYS = (*GAUGE, ROUNDS, DRAFT, ACCEPT, POS, "num_preemptions", "prefix_cache_hits",
        "prefix_cache_queries", "request_success", "generation_tokens")
LINE = re.compile(r'^vllm:(\w+)(?:\{(.*)\})?\s+(\S+)(?:\s+.*)?$')
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse(text, model):
    points = defaultdict(dict)
    for line in text.splitlines():
        if line.startswith("process_start_time_seconds "):
            points["start"][()] = float(line.split()[1])
            continue
        m = LINE.fullmatch(line)
        if not m:
            continue
        key, labels, num = m.groups()
        key = key.removesuffix("_total")
        if key not in KEYS:
            continue
        tags = dict(LABEL.findall(labels or ""))
        if tags.get("model_name", model) != model:
            continue
        num = float(num)
        if not math.isfinite(num) or num < 0:
            continue
        index = tuple(sorted(tags.items()))
        if index in points[key]:
            raise ValueError("重复的指标标签")
        points[key][index] = num
    if not set(points).intersection(KEYS):
        raise ValueError("无目标模型指标")
    return dict(points)


def totals(points):
    return {k: (max if k == GAUGE[2] else sum)(d.values()) for k, d in points.items() if k != POS}


def delta(series, key):
    if len(series) < 2 or any(not x.get(key) for x in series):
        return None
    for a, b in zip(series, series[1:]):
        if a[key].keys() != b[key].keys() or any(b[key][k] < v for k, v in a[key].items()):
            return None
    return {k: series[-1][key][k] - v for k, v in series[0][key].items()}


def analyze(series, n):
    info = {"samples": len(series), "mtp": "unverified", "service_shared": None}
    reduced = [totals(p) for p in series]
    for k in GAUGE:
        info["peak_" + k] = max((p[k] for p in reduced if k in p), default=None)
    if len(series) < 2:
        return dict(info, reason="采样不足")
    if any(x.get("start") != series[0].get("start") for x in series[1:]):
        return dict(info, reason="进程启动时间改变，未使用计数差值")
    for k in ("prefix_cache_hits", "prefix_cache_queries", "generation_tokens", "num_preemptions", "request_success"):
        diff = delta(series, k)
        info[k] = sum(diff.values()) if diff else None
    if info["prefix_cache_queries"] and info["prefix_cache_hits"] is not None:
        info["prefix_hit_fraction"] = info["prefix_cache_hits"] / info["prefix_cache_queries"]
    if info["request_success"] is not None:
        info["service_shared"] = info["request_success"] > n
    if any(reduced[0].get(k, 0) > 0 for k in GAUGE[:2]):
        info["service_shared"] = True
    steps, drafted, kept, pos = (delta(series, k) for k in (ROUNDS, DRAFT, ACCEPT, POS))
    if not all((steps, drafted, kept, pos)) or not steps.keys() == drafted.keys() == kept.keys():
        return dict(info, reason="指标缺失、标签有变或计数回退")
    by_engine = defaultdict(dict)
    for labels, v in pos.items():
        tags = dict(labels)
        idx = tags.pop("position", None)
        by_engine[tuple(sorted(tags.items()))][idx] = v
    if steps.keys() != by_engine.keys() or any(set(p) != {"0","1"} for p in by_engine.values()):
        return dict(info, reason="无法确认两个草稿位置")
    for k, group in by_engine.items():
        if ("model_name" not in dict(k) or sum(group.values()) != kept[k] or group["1"] > group["0"]
                or group["0"] > steps[k] or not kept[k] <= drafted[k] <= 2 * steps[k]):
            return dict(info, reason="模型标签或计数关系异常")
    r, d, a = sum(steps.values()), sum(drafted.values()), sum(kept.values())
    info.update(rounds=r, draft_tokens=d, accepted_tokens=a)
    if not r or not d:
        return dict(info, reason="未观察到草稿增量")
    return dict(info, mtp="observed" if a else "none_accepted", acceptance_rate=a / d,
                acceptance_per_position=[sum(v[str(i)] for v in by_engine.values()) / r for i in (0,1)],
                mean_acceptance_length=1 + a / r)


class Monitor:
    def __init__(self, bench, label):
        self.b = bench
        self.label = label
        self.stop = threading.Event()
        self.samples = []
        self.errors = 0
        self.thread = None

    def take(self):
        try:
            p = parse(self.b.http.fetch("/metrics", timeout=5), self.b.args.model)
        except (ValueError, TypeError, IndexError):
            self.errors += 1
            return False
        self.samples.append(p)
        point = totals(p)
        for labels, value in p.get(POS, {}).items():
            idx = dict(labels).get("position")
            if idx in ("0", "1"):
                name = POS + "_" + idx
                point[name] = point.get(name, 0) + value
        self.b.append("metrics.jsonl", dict(phase=self.label, time=stamp(), **point))
        return True

    def poll(self):
        try:
            started = last_log = time.monotonic()
            while not self.stop.wait(self.b.args.sample_interval):
                valid = self.take()
                now = time.monotonic()
                if now - last_log >= 15 and not self.stop.is_set():
                    last_log = now
                    info = totals(self.samples[-1]) if valid else {}
                    self.b.log(f"[{self.label}] 已过 {now-started:.0f}s，客户端在途 {self.b.active}，"
                               f"端点运行 {info.get(GAUGE[0], '—')}，排队 {info.get(GAUGE[1], '—')}")
        except Exception:
            self.errors += 1

    def begin(self):
        if self.b.args.no_metrics:
            return
        if self.take():
            self.thread = threading.Thread(target=self.poll, daemon=True)
            self.thread.start()
        else:
            self.b.log("未取得端点指标，本阶段仍采集客户端性能。")

    def finish(self, n):
        self.stop.set()
        if self.thread:
            self.thread.join()
            self.take()
        result = analyze(self.samples, n)
        result["sample_errors"] = self.errors
        if self.errors:
            result.update(mtp="unverified", reason="指标采样有缺口")
            for name in ("acceptance_rate", "acceptance_per_position", "mean_acceptance_length"):
                result.pop(name, None)
        return result
