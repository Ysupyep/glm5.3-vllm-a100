"""Offline, self-contained HTML report. Never includes prompts or completions."""
from html import escape


def num(x, digits=2):
    return "—" if x is None else f"{x:.{digits}f}"


def pct(x):
    return "—" if x is None else f"{100*x:.1f}%"


def h(x):
    return escape(str(x)) if x is not None else "—"


def counts(d):
    return " · ".join(f"{k} × {v}" for k,v in d.items()) or "—"


def table(headers, rows):
    head = "".join(f"<th>{h(s)}</th>" for s in headers)
    body = "".join("<tr>" + "".join(f"<td>{h(s)}</td>" for s in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


STYLE = """
*{box-sizing:border-box}body{color:#163247;background:#f2f5f7;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;margin:0}
main{max-width:1360px;margin:0 auto;padding:28px 3vw 52px}header{background:#102e45;color:#fff;padding:26px 30px;border-radius:14px}
h1{font-size:clamp(22px,3.5vw,32px);margin:3px 0 9px;line-height:1.25}header div{color:#b4ccd9;overflow-wrap:anywhere}
h2{font-size:20px;margin:28px 0 10px}p{margin:9px 0;color:#466174;overflow-wrap:anywhere}
b{font-weight:700;color:#6ee6d2}b.fail{color:#ffc689}.scroll{overflow:auto;border-radius:10px;border:1px solid #dbe4eb}
table{width:100%;border-spacing:0;background:white;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:10px 14px}th{background:#e0eaef;color:#335063}td{border-top:1px solid #e6eef4}
td:first-child,th:first-child{text-align:left;font-weight:600}tbody tr:hover{background:#f2fcfb}
.error{background:#fff3e4;padding:12px;border-left:3px solid #be6516;color:#763a0a}
@media print{body{background:white}main{padding:0}header{background:white;color:black;padding:0}header div,b,b.fail{color:#222}
h2{break-after:avoid}.scroll{overflow:visible}table{font-size:9px;white-space:normal}th,td{padding:4px}tr{break-inside:avoid}}
"""


def render(result):
    cfg, details, phases = result["config"], result["details"], result["phases"]
    pre = result.get("preflight", {})
    ok = result["passed"]
    status = "样本检查通过" if ok else "未全部通过"
    lines = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             f'<title>{h(cfg["run_id"])} · 模型测试</title><style>{STYLE}</style></head><body><main>',
             f'<header><b class="{"" if ok else "fail"}">{status}</b>　/　{h(cfg["scenario"])}',
             f'<h1>{h(cfg["model"])} 性能与任务准确性</h1>',
             f'<div>vLLM {h(pre.get("version","待确认"))}　·　{h(cfg["base_url"])}　·　{h(cfg["run_id"])}</div>',
             f'<div>{h(result["started_at"])} 至 {h(result["finished_at"])}　·　种子 {h(cfg["seed"])}</div></header>']
    add = lines.append
    if result.get("error"):
        add(f'<p class="error">{h(result["error"])}</p>')
    missing = [k for k in result["planned"] if k not in details]
    if missing:
        add(f'<p>未完成的场景　{h(" / ".join(missing))}</p>')
    if phases:
        add("<h2>吞吐和等待时间</h2>")
        add(table(["阶段", "通过 / 请求", "客户端峰值并发", "输入范围", "成功输出量", "输出 tok/s", "成功 QPS", "阶段秒数", "失败原因"],
                  [[p["label"], f'{p["passed"]} / {p["requests"]}',p["client_peak"],
                    f'{p["prompt_tokens"]["min"]}–{p["prompt_tokens"]["max"]}' if p["passed"] else None,
                    p["total_success_tokens"], num(p["aggregate_tps"]), num(p["successful_qps"],4),
                    num(p["wall_s"]), counts(p["triggers"])] for p in phases]))
        add("<p>有效吞吐按通过请求的输出量除以整段墙钟时间计算，包含等待在途请求结束的时间。固定长度测试只查输出量和传输完整性。预热单列。</p>")
        add(table(["阶段", "首增量 P50", "首增量 P95", "首正文 P95", "首工具 P95", "总耗时 P95", "最大停顿", "解码估算 P50"],
                  [[p["label"], num(p["ttft_s"]["p50"]), num(p["ttft_s"]["p95"]),
                    num(p["first_content_s"]["p95"]), num(p["first_tool_s"]["p95"]),
                    num(p["elapsed_s"]["p95"]), num(p["max_gap_s"]["max"]), num(p["decode_tps"]["p50"])]
                   for p in phases]))
        add("<p>时间单位为秒。首增量包括思考、正文和工具参数。各列仅统计通过请求中有该事件的样本，缺测显示 —。解码估算单位为 tok/s，分块合并可能高估速度。样本不足 20 时 P95 仅供排查。</p>")
    if "capacity" in details and cfg.get("mode") == "mixed":
        add("<h2>短输入与长输入</h2>")
        add(table(["阶段", "目标 tokens", "通过 / 请求", "首增量 P95 秒", "总耗时 P95 秒", "贡献 tok/s"],
                  [[p["label"], n, f'{z["passed"]} / {z["requests"]}', num(z["ttft_s"]["p95"]),
                    num(z["elapsed_s"]["p95"]), num(z["aggregate_tps"])]
                   for p in phases for n,z in p.get("by_input",{}).items()]))
    if cfg.get("slo_ttft") or cfg.get("slo_total"):
        add("<h2>时延达标情况</h2>")
        add(f'<p>首增量上限 {num(cfg["slo_ttft"])} 秒，总耗时上限 {num(cfg["slo_total"])} 秒。0 表示关闭该项。分母包括失败样本，时延目标单独评价。</p>')
        add(table(["阶段", "达标 / 请求", "达标比例", "达标 QPS"],
                  [[p["label"], f'{p["slo_passed"]} / {p["requests"]}', pct(p["slo_fraction"]), num(p["goodput_qps"],4)]
                   for p in phases if "slo_passed" in p]))
    if "prefix" in details:
        d = details["prefix"]
        labels = {"unknown":"缺命中明细", "more_cached":"命中更多", "no_advantage":"未见更多命中", "excluded":"已排除"}
        add("<h2>复用前缀能节省多少首增量时间</h2>")
        add(f'<p>有效组 {d["valid_pairs"]} / {d["planned_pairs"]}，节省中位数 {num(d["median_ttft_saved_s"])} 秒，降幅中位数 {num(d["median_ttft_reduction_pct"])}%。负数表示变慢。{h(d["scope"])}</p>')
        add(table(["组", "新前缀秒数", "复用秒数", "节省秒数", "缓存增量 tokens", "证据"],
                  [[i,num(z["ttft_s"].get("control")),num(z["ttft_s"].get("reuse")),num(z.get("ttft_saved_s")),
                    z.get("cached_tokens_delta"), labels[z["evidence"]]] for i,z in enumerate(d["pairs"],1)]))
    if "context" in details:
        d = details["context"]
        add("<h2>长文关联与计算</h2>")
        add(table(["目标 tokens", "八项全对 / 请求", "完整准确率", "前段全对", "中段全对", "尾段全对", "净额正确"],
                  [[z["target_tokens"], f'{z["passed"]} / {z["requests"]}',pct(z["exact_rate"]),
                    *[z["group_hits"][k] for k in ("head","middle","tail","calculation")]] for z in d["levels"]]))
        add(f'<p>{h(d["scope"])}</p>')
    if "workflow" in details:
        d = details["workflow"]
        add(f'<h2>工具链完整通过 {d["sessions_passed"]} / {d["planned_sessions"]} 个会话</h2>')
        add(table(["批 / 会话", "正确工具轮", "最大输入", "总耗时（秒）", "失败阶段", "结果"],
                  [[f'{z["batch"]} / {z["session"]}',z["valid_tool_turns"],z["prompt_max"],num(z["session_s"]),
                    z.get("failed_stage"),"通过" if z["passed"] else ", ".join(z["triggers"])] for z in d["sessions"]]))
    if phases and not cfg["no_metrics"]:
        add("<h2>服务端指标与 MTP</h2>")
        rows = []
        for p in phases:
            m = p["metrics"]
            state = "疑似混流" if m["service_shared"] else "未见额外请求" if m["service_shared"] is False else "未知"
            positions = m.get("acceptance_per_position", [])
            rows.append([p["label"],m["samples"],num(m.get("peak_num_requests_running"),0),
                         num(m.get("peak_num_requests_waiting"),0),pct(m.get("peak_kv_cache_usage_perc")),
                         pct(m.get("prefix_hit_fraction")),num(m.get("num_preemptions"),0),
                         pct(m.get("acceptance_rate")), " / ".join(map(pct,positions)) or "—",
                         num(m.get("mean_acceptance_length")),state,m.get("reason","已观察草稿")])
        add(table(["阶段","采样","运行峰值","排队峰值","KV 峰值","前缀命中","抢占","接受率","位置 1 / 2","平均接受长度","其他流量","说明"], rows))
        add("<p>端点增量可能包含其他并发流量，短请求可能落在两次采样之间。接受率按接受数除以草稿数计算，位置接受率按轮数计算。实测提速需要独占窗口、同一批任务及开关 MTP 的对照。</p>")
    else:
        add("<p>本次未采集端点指标。</p>")
    add("<p>完整分位数、运行参数和各阶段详情见同目录 summary.json。单次抽样不能确认可持续并发上限或生产可用性。</p></main></body></html>")
    return "\n".join(lines)
