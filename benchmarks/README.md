# GLM-5.3 性能与任务质量测试

使用 Python 3.9 或更高版本，只依赖标准库。以下命令在仓库根目录执行。所有业务样本均为合成数据。工具调用由本地模拟，不执行外部函数，不会启停容器或清空缓存。在线场景会产生真实推理负载。

## 离线预览、打包与自测

```bash
python3 -B benchmarks quick --dry-run
python3 -B benchmarks/build.py
GLM_BENCH_PYZ="$PWD/benchmarks/dist/glm53_bench.pyz" python3 -B -m unittest discover -s benchmarks
```

自测只连接本机临时模拟服务，不代表真实推理性能。需要在其他机器测试时，只复制 `benchmarks/dist/glm53_bench.pyz`，将下文的 `python3 -u benchmarks` 替换为 `python3 -u ./glm53_bench.pyz`。可通过 `--base-url`、`--model` 和 `--max-model-len` 指定可信的 vLLM 地址、服务模型名和上下文窗口。默认合成数据种子为 53。

## 先做一轮短测

先确认服务处于空闲状态。程序依次测定长生成、前缀复用、跨段取数和分页工具调用，成功路径共 12 次推理，最高 2 个并发，另有分词、健康和指标查询。任一场景失败会停止后续场景。

```bash
python3 -u benchmarks quick --require-idle
```

- 默认直连 `http://127.0.0.1:8000/v1`，模型 `glm-5.3`。预检要求 `/health`、`/version` 和 `/v1/models` 返回符合预期的结果，包括 0.31.0 和窗口 524288。API 无法核实 TP8、PP4、CUDA Graph 或全部启动参数。
- `--require-idle` 在预检和每个阶段开始时检查模型的运行数和等待数，非零或缺指标就停止。它无法独占服务，也无法预知之后到达的业务方请求。多档、长文和持续测试安排在业务停流的测试窗口，逐条执行。
- 给四种场景或 `quick` 命令末尾加 `--dry-run` 可预览参数，全程不联网。若 Python 路径不同，可换成 `python3`。需要鉴权时使用环境变量 `GLM53_API_KEY`，密钥随请求发送给指定的服务，避免写入命令或报告。
- 有指标时约每 15 秒显示一次在途、运行与排队数量。按一次 Ctrl+C 停止新增请求，等待在途请求结束并保存已完成记录。退出码 0 表示场景样本通过，1 表示有失败，2 表示参数、预检或执行异常，130 表示中止。端点指标和时延目标单独判断。
- 每个场景都能单独运行。若网关不开放 `/metrics`，且已从外部确认空闲，可以将 `--require-idle` 换为 `--no-metrics`，此时没有 MTP、队列、KV 或其他流量提示。除了 workflow，其余场景都用 `/tokenize` 校准含模板的输入长度。

## 1　并发曲线与持续负载

### 固定输出，比较有效吞吐

```bash
python3 -u benchmarks capacity --mode fixed --levels 1,2,4,8 --waves 3 --warmup 1 --input 1024 --out 512 --slo-ttft 10 --slo-total 60 --require-idle
```

预热 1 次单列。正式阶段共 45 次，每个并发槽连续完成 3 个请求。每次目标输入约 1024 tokens，强制输出 512 tokens。每个请求靠前的批次号都变化，减少跨请求复用。固定长度用 `min_tokens=max_tokens` 和 `ignore_eos=true`。必须有完整流、有效用量、恰好 512 个输出 token 和 `finish_reason=length`。思考也占预算，此项不评估正文完整性。出现异常就停止补充新请求并停止升档。

优先看 **有效输出 tok/s、首增量和首正文 P95、达标 QPS**。示例中的 10 秒和 60 秒只演示如何输入目标。按业务方实际要求替换，或省略两项。质量正确和时延达标分别统计。如果加并发后达标 QPS 降低、排队和抢占上升，保留前一档复测。确认 8 档稳定、业务已隔离后，再单独试 `--levels 16,24,32`。服务上限 32 无法证明能持续服务 32 个长文用户。

### 混合输入，持续测试

```bash
python3 -u benchmarks capacity --mode mixed --levels 2,4 --seconds 300 --input 2048 --out 1536 --slo-ttft 15 --slo-total 90 --require-idle
```

每档连续提交 5 分钟，阶段末等待在途请求结束，另有 1 次预热。每 4 个请求中第 2 个使用约 8192 tokens，其他约 2048 tokens。要求从干扰数据中提取两组签收数、扣除重复数，只返回正确 JSON。此场景输出按真实停止条件结束，达到上限算截断。按输入长度分列贡献吞吐及延迟。`--seconds` 与 `--waves` 二选一。闭环负载在每个请求结束后补充下一个，实际并发看客户端峰值和端点采样，不能直接外推固定到达率下的排队表现。

## 2　相同长度下比较前缀复用

```bash
python3 -u benchmarks prefix --prefix-tokens 8192 --pairs 4 --prefix-output 1024 --require-idle
```

每组先用甲组问题建立共享前缀，再比较同一份乙组问题的复用版本和新前缀版本。后两次请求仅改开头的批次编号，分词长度必须相同，组间交替先后顺序。4 组总计 12 次。校验工单号和确认数，错误组排除并停止。报告显示每组的新旧首增量时间、节省秒数与中位降幅。负数表示变慢。缺少逐请求 `cached_tokens` 时只报告延迟差，端点命中率无法证明某条请求命中。

## 3　长文定位、版本纠错和结算

```bash
python3 -u benchmarks context --lengths 8192,32768,131072 --reps 3 --output 2048 --first-token-timeout 900 --request-timeout 2400 --require-idle
```

每档 3 个独立样本，串行共 9 次。用 `/tokenize` 校准后再用 `usage.prompt_tokens` 复核，允许偏差 48 tokens。前段找工单和批次，中段按最高版本取复核记录，尾段按复核号核销，最后计算净额。故意把旧版本放在后面，加入同结构的干扰链和前导零编号。报告分别统计 8 个字段、前中尾三组和计算结果。失败请求计入端到端通过率分母。因截断或空响应而未进入字段评分的样本标记为 `scored=false`，不能推断 8 个字段都答错。连接、HTTP、流中断或超时会停止后续长文测试。

仅在独占时段且低档稳定后，再选跑接近窗口上限的单样本。目标输入 522240，输出最多 1024，另外留 1024 给长度波动。此项可能长时间占用 GPU。窗口支持、实际可完成、任务答对要分别记录。

```bash
python3 -u benchmarks context --lengths 522240 --reps 1 --output 1024 --first-token-timeout 2400 --request-timeout 3600 --require-idle
```

## 4　并行 Agent 与多轮工具调用

```bash
python3 -u benchmarks workflow --agents 2 --workflow-reps 2 --pages 3 --distractors 8 --tool-choice auto --workflow-max-tokens 2048 --require-idle
```

共 4 个模拟会话，每批并发 2 个。每个会话查询批次、依次读 3 页、查超时规则、计算汇总，最多 6 次推理，合计最多 24 次。核对工具名称、参数、分页游标、末页回执和最终的 6 个字段。模拟工具只返回预先生成的数据，模型提供的函数名不会被执行。会话出错就结束该会话，等同批结束后停止下一批。

优先看 **完整会话通过数**。`WF_TOOL_COUNT` 表示未按要求提供一次调用，`WF_TOOL_ORDER` 表示选错工具，`WF_WRONG_ARGUMENTS` 表示参数错误，`WF_WRONG_SUMMARY` 表示最终汇总错误，`WF_FOREIGN_REFERENCE` 表示回答出现同批其他会话的合成编号，需复测确认。可以在相同种子下改用 `--tool-choice required` 复测工具轮，分别记录两种模式的结果。

## 读报告

每次运行输出独立目录 `~/glm53-bench-results/<运行编号>/`。将其中的 **report.html** 下载到本机直接打开。报告自包含，离线可读。程序不写入请求内容、模型原文、推理内容、工具参数或密钥。报告包含内部端点，按内部材料保管。

| 文件 | 用途 |
|---|---|
| `summary.json` | 配置、预检、场景细节和各阶段指标，含分位数、有效样本量和错误类型 |
| `report.html` | 吞吐、等待、时延达标、准确率、缓存和 MTP 汇总 |
| `requests.jsonl` | 每次生成结束追加一条，按阶段、会话、轮次或输入档定位失败 |
| `phases.jsonl` | 已结束阶段的完整统计 |
| `metrics.jsonl` | 端点采样，默认每 2 秒一次并在阶段开始和结束时采集。缺指标时可能没有此文件 |

文件时间戳使用 UTC，目录名使用运行脚本的机器的系统时间。测试窗口内保持同一部署和相同 `--seed`。重复运行时，容量、长文和前缀场景会更换开头标记。工具场景为复测保持相同工单，可能复用已有缓存。

| 指标 | 计算方法与限制 |
|---|---|
| 首增量 TTFT | 从发送开始到首个非空思考、正文或工具名称和参数。忽略角色空帧。分别记录 `reasoning` 或 `reasoning_content`、正文和工具首次出现时间。业务方看正文时重点看首正文 |
| 有效吞吐 | 通过的输出 token 总数 ÷ 整个阶段用时，包含在途请求收尾。输出量按服务端 usage，可能包含思考。阶段前校准和端点快照不计入 |
| 单请求解码估算 | (输出 token 数 − 1) ÷ 首末有效流增量间隔。单块或间隔过短时不计算。MTP、缓冲和解析器合并输出都可能使估算偏高 |
| 延迟分位数 | 只统计通过请求中实际观测到的事件。P50 为中位数，P95 和 P99 取向上取整的次序统计量。小样本需同时看失败数和原始记录 |
| 达标 QPS | 业务检查通过且满足指定延迟目标的请求数 ÷ 阶段用时。达标率分母包含失败请求 |
| MTP | 按端点计数增量计算。接受率为接受 token 数 ÷ 草稿 token 数，平均接受长度为 1 + 接受数 ÷ 草稿轮数，两位置的接受率各按轮数计算。出现缺样、计数回退、标签异常或没有草稿时标记未确认 |
| 端点负载 | 运行、等待和 KV 的峰值为采样峰值。检测到其他流量只做提示。独占并保持输入、输出、种子和缓存条件一致的开关对照才适合评估 MTP 加速比 |

HTTP 200 仍需看到完整流、终止原因和有效用量。`FIRST_TOKEN_TIMEOUT` 表示没有及时收到有效增量，`STREAM_IDLE_TIMEOUT` 表示生成过程中停顿过长，`MISSING_DONE` 表示流未正常收尾，`TRUNCATED_OUTPUT` 表示业务输出被限长，均需单独排查。请求默认连接 10 秒、首增量 240 秒、流间隔 120 秒、总时长 1800 秒，可用各场景 `--help` 查参数。

## 复测单个样本

将 `RUN` 指向原运行目录，按 `requests.jsonl` 里的 `id` 选择请求。下例对应完整短测中的第 7 次长文推理和第 12 次工具会话汇总。若实际编号不同，请替换。默认只读取本地报告，还原合成样本并显示原请求信息，工具会话还会打印标准答案，不访问网络。

```bash
RUN="$HOME/glm53-bench-results/运行编号"
python3 -u benchmarks replay-context "$RUN" --request 7 --output 4096
python3 -u benchmarks replay-workflow "$RUN" --request 12
```

确认空闲后同时提供 `--run` 和 `--base-url` 才会在线复测。程序核对原目标及模型名，要求有可用的 `/metrics` 和空闲端点。复测工具不会从报告中取得凭据或决定请求发送地址。使用非默认模型名时另传 `--model`。

```bash
python3 -u benchmarks replay-context "$RUN" --request 7 --output 4096 --run --base-url http://127.0.0.1:8000/v1
python3 -u benchmarks replay-workflow "$RUN" --request 12 --run --base-url http://127.0.0.1:8000/v1
```

长文复测可单独提高输出预算，仍须满足窗口限制。工具复测按原种子重新生成整段会话，之前的模型输出不会被逐字重放。对照结果写在新目录的 `comparison.json` 中，工具汇总复测仅额外保留符合格式的超时工单编号和累计超时分钟数。保留原目录用于比对，不要上传包含服务地址或本地路径的运行结果。
