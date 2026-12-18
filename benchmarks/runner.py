"""GLM-5.3 / vLLM 0.31.0 performance suite. Python 3.9+ standard library."""
import argparse
import json
import math
import os
import secrets
import signal
import statistics
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import capacity
import context
import prefix
import report
import replay
import telemetry
import transport
import workflow

SCENARIOS = {"capacity": capacity, "prefix": prefix, "context": context, "workflow": workflow}
QUICK = {
    "capacity": "--mode fixed --input 1024 --out 128 --levels 1,2 --waves 1 --warmup 0",
    "prefix": "--prefix-tokens 2048 --pairs 1",
    "context": "--lengths 4096 --reps 1",
    "workflow": "--agents 1 --pages 2 --distractors 3",
}


def cli():
    root = argparse.ArgumentParser(description="GLM-5.3 四机性能与准确性测试，建议先用 quick --dry-run")
    subs = root.add_subparsers(dest="scenario", required=True)
    for name in ("quick", *SCENARIOS):
        desc = "四项短测，最多 12 次推理，峰值并发 2" if name == "quick" else SCENARIOS[name].TITLE
        p = subs.add_parser(name, help=desc, description=desc, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        p.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="直连 API，密钥可用 GLM53_API_KEY 环境变量")
        p.add_argument("--model", default="glm-5.3", help="服务模型名")
        p.add_argument("--output-dir", default="~/glm53-bench-results", help="每次运行新建独立子目录")
        p.add_argument("--max-model-len", type=int, default=524288, help="要求与服务返回的窗口长度一致")
        p.add_argument("--seed", type=int, default=53, help="合成数据种子")
        p.add_argument("--dry-run", action="store_true", help="仅检查参数、显示计划，不联网")
        p.add_argument("--require-idle", action="store_true", help="预检和每阶段开始时，端点非空闲或缺运行/排队指标则停止")
        p.add_argument("--no-metrics", action="store_true", help="不访问 /metrics，禁用 MTP 等端点统计")
        p.add_argument("--sample-interval", type=float, default=2, help="端点采样间隔（秒）")
        for key, value, desc in (("connect", 10, "连接"), ("first-token", 240, "首个有效增量"),
                                 ("idle", 120, "相邻有效增量"), ("request", 1800, "整次生成请求")):
            p.add_argument(f"--{key}-timeout", type=float, default=value, help=desc + "超时（秒）")
        if name != "quick":
            SCENARIOS[name].configure(p)
    replay.configure(subs)
    return root


def plan(a):
    url = transport.endpoint(a.base_url)
    if url.port == 0 or not a.model.strip():
        raise ValueError("端口或模型名无效")
    if a.require_idle and a.no_metrics:
        raise ValueError("--require-idle 需要开启指标采样")
    if not 0.5 <= a.sample_interval <= 300:
        raise ValueError("采样间隔应在 0.5–300 秒内")
    for k, v in vars(a).items():
        if k.endswith("_timeout") and not 0 < v <= 86400:
            raise ValueError(k + " 必须大于 0 且不超过一天")
    if not 2048 <= a.max_model_len <= 524288:
        raise ValueError("窗口长度应在 2048–524288 tokens 内")
    if a.scenario == "quick":
        for name, flags in QUICK.items():
            child = argparse.ArgumentParser()
            SCENARIOS[name].configure(child)
            child.parse_args(flags.split(), namespace=a)
    selected = list(QUICK) if a.scenario == "quick" else [a.scenario]
    for name in selected:
        SCENARIOS[name].validate(a)
    return selected


def percentile(values, pct):
    return sorted(values)[math.ceil(len(values)*pct/100)-1] if values else None


def summarize(rows, seconds, args):
    ok = [x for x in rows if not x["triggers"]]
    tokens = sum(x["completion_tokens"] for x in ok)
    seconds = max(seconds, 1e-6)
    out = dict(requests=len(rows), passed=len(ok), failed=len(rows)-len(ok),
               wall_s=round(seconds, 6), total_success_tokens=tokens,
               aggregate_tps=round(tokens/seconds, 3), successful_qps=round(len(ok)/seconds, 5),
               triggers=dict(Counter(t for x in rows for t in x["triggers"])))
    for k in ("ttft_s", "first_content_s", "first_reasoning_s", "first_tool_s", "elapsed_s",
              "max_gap_s", "decode_tps", "prompt_tokens", "completion_tokens"):
        values = [x[k] for x in ok if x.get(k) is not None]
        out[k] = dict(count=len(values), p50=round(statistics.median(values), 6) if values else None,
                      p95=percentile(values, 95), p99=percentile(values, 99),
                      min=min(values, default=None), max=max(values, default=None))
    t, e = getattr(args, "slo_ttft", 0), getattr(args, "slo_total", 0)
    if t or e:
        good = [x for x in ok if (not t or x["ttft_s"] <= t) and (not e or x["elapsed_s"] <= e)]
        out.update(slo_passed=len(good), slo_fraction=len(good)/len(rows) if rows else None,
                   goodput_qps=round(len(good)/seconds, 5))
    return out


class Bench:
    def __init__(self, a, folder):
        self.args, self.folder = a, folder
        key = os.environ.get("GLM53_API_KEY", "")
        if key and (not key.isascii() or not key.isprintable() or any(c.isspace() for c in key)):
            raise ValueError("GLM53_API_KEY 格式无效")
        self.http = transport.HTTP(a, key)
        self.lock = threading.RLock()
        self.halt = threading.Event()
        self.phases = []
        self.serial = 0
        self.scenario = None
        self.active = self.peak = 0

    def log(self, text):
        with self.lock:
            print(text, flush=True)

    def append(self, file, row):
        with self.lock, (self.folder/file).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def cancelled(self):
        return self.halt.is_set()

    def checkpoint(self):
        if self.cancelled():
            raise KeyboardInterrupt

    def count(self, messages):
        self.checkpoint()
        return self.http.count(messages)

    def chat(self, *args, **kwargs):
        self.checkpoint()
        with self.lock:
            self.active += 1
            self.peak = max(self.active, self.peak)
        try:
            return self.http.chat(*args, **kwargs)
        finally:
            with self.lock:
                self.active -= 1

    def record(self, response, **tags):
        with self.lock:
            self.serial += 1
            row = {k:v for k, v in response.items() if k not in ("content","reasoning_content","tool_calls","error_text")}
            row.update(tags, scenario=self.scenario, phase=self.label, id=self.serial,
                       elapsed_in_phase_s=round(time.perf_counter()-self.start, 6),
                       content_chars=len(response["content"]), reasoning_chars=len(response["reasoning_content"]),
                       tool_count=len(response["tool_calls"]), passed=not response["triggers"])
            self.rows.append(row)
            self.append("requests.jsonl", row)
            state = "OK" if row["passed"] else ",".join(row["triggers"])
            self.log(f"#{self.serial} [{state}] {self.label} 入/出 {row['prompt_tokens']}/{row['completion_tokens']} "
                     f"首增量 {report.num(row['ttft_s'])}s 正文 {report.num(row['first_content_s'])}s "
                     f"工具 {report.num(row['first_tool_s'])}s 总耗时 {row['elapsed_s']:.2f}s")

    def idle(self, points=None):
        if not self.args.require_idle:
            return
        if points is None:
            points = telemetry.parse(self.http.fetch("/metrics", timeout=5), self.args.model)
        for k in telemetry.GAUGE[:2]:
            values = points.get(k, {})
            if not values or not all(dict(labels).get("model_name") == self.args.model for labels in values):
                raise ValueError("无法确认目标模型的运行和等待指标，已停止")
            if any(values.values()):
                raise ValueError("端点仍有运行中或排队请求，已停止提交")

    @contextmanager
    def window(self, label):
        self.checkpoint()
        self.rows, self.label, self.peak = [], label, 0
        m = telemetry.Monitor(self, label)
        m.begin()
        try:
            if self.args.require_idle and not m.samples:
                raise ValueError("阶段开始前无可用指标，已停止")
            self.idle(m.samples[0] if m.samples else None)
        except BaseException:
            m.finish(0)
            raise
        self.log(f"\n[{label}] 开始")
        self.start = time.perf_counter()
        try:
            yield
        finally:
            seconds = time.perf_counter() - self.start
            stats = summarize(self.rows, seconds, self.args)
            if self.scenario == "capacity":
                groups = sorted({x["target_tokens"] for x in self.rows})
                stats["by_input"] = {}
                for n in groups:
                    part = [x for x in self.rows if x["target_tokens"] == n]
                    # Same denominator for all sizes. Throughput is each size's contribution.
                    stats["by_input"][str(n)] = summarize(part, seconds, self.args)
            metrics = m.finish(len(self.rows))
            stats.update(label=label, scenario=self.scenario, metrics=metrics, client_peak=self.peak)
            self.phases.append(stats)
            self.append("phases.jsonl", stats)
            self.log(f"[{label}] 通过 {stats['passed']}/{stats['requests']}，有效输出 {stats['aggregate_tps']} tok/s，"
                     f"首增量 P95 {report.num(stats['ttft_s']['p95'])}s，总耗时 P95 {report.num(stats['elapsed_s']['p95'])}s，"
                     f"MTP 接受率 {report.pct(metrics.get('acceptance_rate'))}")
            if metrics["service_shared"]:
                self.log("检测到其他流量迹象，端点指标不能单独归因。")
            if "slo_fraction" in stats:
                self.log(f"时延达标 {report.pct(stats['slo_fraction'])}，达标吞吐 {stats['goodput_qps']} req/s")


def run(a, selected):
    folder = Path(a.output_dir).expanduser().resolve()/a.run_id
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    b = Bench(a, folder)
    b.log(f"结果目录 {folder}")
    result = dict(started_at=transport.stamp(), config=vars(a), planned=selected, details={},
                  phases=b.phases, passed=False)
    status = 1
    old_handler = None

    def interrupt(*_):
        if b.cancelled():
            raise KeyboardInterrupt
        b.halt.set()
        print("\n停止提交，等待在途请求结束。", flush=True)

    if threading.current_thread() is threading.main_thread():
        old_handler = signal.signal(signal.SIGINT, interrupt)
    try:
        result["preflight"] = b.http.preflight()
        b.idle()
        b.log(f"已确认 vLLM {result['preflight']['version']}，模型 {a.model}，窗口 {a.max_model_len}")
        for name in selected:
            b.checkpoint()
            b.scenario = name
            b.log(f"\n=== {SCENARIOS[name].TITLE} ===")
            before = len(b.phases)
            info = SCENARIOS[name].run(b)
            result["details"][name] = info
            b.checkpoint()
            phases = b.phases[before:]
            if info.get("passed") is False or not phases or any(p["failed"] or not p["requests"] for p in phases):
                b.log("存在未通过的请求，停止后续场景。")
                break
        else:
            result["passed"] = True
            status = 0
    except KeyboardInterrupt:
        result["error"] = "操作员中止"
        status = 130
    except (ValueError, RuntimeError) as exc:
        result["error"] = str(exc)
        status = 2
    except Exception as exc:
        result["error"] = "执行异常 " + type(exc).__name__
        status = 2
    finally:
        if old_handler is not None:
            signal.signal(signal.SIGINT, old_handler)
        result.update(finished_at=transport.stamp(), exit_code=status)
        (folder/"summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        (folder/"report.html").write_text(report.render(result), encoding="utf-8")
        if "error" in result:
            b.log(result["error"])
        b.log(f"\n{'样本检查通过' if result['passed'] else '未全部通过'} · 记录 {b.serial} 次推理 · {folder/'report.html'}")
    return status


def main(argv=None):
    parser = cli()
    a = parser.parse_args(argv)
    if a.scenario.startswith("replay-"):
        return replay.main(a)
    try:
        selected = plan(a)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"目标 {a.base_url}  {a.model}  顺序 {' → '.join(selected)}", flush=True)
    if a.dry_run:
        print("仅预览，不联网\n" + json.dumps(vars(a), ensure_ascii=False, indent=2))
        return 0
    a.run_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + a.scenario + "_" + secrets.token_hex(4)
    try:
        return run(a, selected)
    except (ValueError, OSError) as exc:
        print(f"无法完成测试或写入结果，{type(exc).__name__}。请检查路径、磁盘和环境变量。", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
