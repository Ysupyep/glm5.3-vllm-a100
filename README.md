# GLM-5.3 在 32 张 A100 上的部署与评测

**vLLM 0.31.0 · SM80 · TP8 × PP4 · MTP 2 · W4A16**

这个仓库记录了一次从 vLLM 0.30.0 迁到 0.31.0 的四机部署。重点是在 A100 上选择兼容的稀疏注意力实现，以及在同步流水线调度下控制同一请求再次进入解码的时机。

[重建补丁](patches/README.md) · [部署步骤](deploy/README.md) · [评测工具](benchmarks/README.md) · [实测结果](docs/performance.md) · [验收与排障](docs/operations.md)

## 先看实测

| 场景 | 观测结果 | 如何解读 |
|---|---|---|
| 2 个并发会话，每个会话最多 6 次请求 | 4/4 会话通过，整批有效吞吐 50.7–53.9 tok/s | 两批样本，包含思考、模拟工具调用和最终汇总 |
| 4 个并发会话 | 7/8 会话通过，整批有效吞吐 54.2–74.7 tok/s | 有一次汇总漏算一条工单，单会话复测也出现漏算 |
| 128K 跨段检索和计算 | 2/3 完整通过，另 1 条没有可评分正文 | 失败样本耗尽了 2,048 个输出 token，需单独复测 |

以上为原部署小样本结果。吞吐按整批通过校验的输出计量，包含思考 token。端点并未保证独占。没有在同等条件下完成关闭 MTP 的对照组，无法从接受率推导提速倍数。详见[逐批数据和失败分析](docs/performance.md)。

## 先在本地试跑

使用 Python 3.10+，工具只依赖标准库。以下两条命令不联网、不需要 GPU，也不会创建容器。

```bash
python3 deploy/node.py plan --rank 0
python3 benchmarks quick --dry-run
```

已有兼容端点可直接使用[评测工具](benchmarks/README.md)。准备新集群时先[构建补丁](patches/README.md)，再按[节点部署说明](deploy/README.md)逐台预检。仓库不含权重或镜像。

## 为什么这样配置

```text
                         一套模型 · 78 层
客户端 ──▶ rank 0 ──────▶ rank 1 ──────▶ rank 2 ──────▶ rank 3
           18 层           20 层           20 层           20 层
           TP8             TP8             TP8             TP8
           API             headless        headless        headless
```

| 设计 | 参数与边界 |
|---|---|
| 4 台 Linux x86-64，每台 8 × A100 40 GB | 每台内部使用张量并行，四个阶段共同完成一次推理。只有 rank 0 提供 API |
| 稀疏注意力 | 通过 7 个差异文件和 4 个新增模块生成 11 个只读挂载文件，避免覆盖整个 vLLM 包 |
| 同步调度 | V2 runner、PP4、MTP 两个草稿位置。调度器对配置有显式检查，修改并行度前需要重新评估 |
| 模型计算和缓存 | BF16，KV 类型为 `auto`，启用分块预填充和前缀缓存，显存利用率参数 0.85 |
| 执行模式 | 未强制 `--enforce-eager`。CUDA Graph 是否完成捕获以实际启动日志为准 |
| 请求预算 | 窗口配置 524,288，每步最多调度 2,048 tokens，序列上限 32。尚未证明 512K 任务质量或 32 路持续吞吐 |

[调度器源码](patches/new/vllm/v1/core/sched/glm53_pp_scheduler.py) 保留上游的计数和分块状态更新，随后把已完成预填充的请求推迟到允许解码的流水线步。每个补丁都对应固定版本和哈希，跨版本迁移时请重新验证。

## 自测

在仓库根目录执行。要覆盖归档重建测试，先按[补丁说明](patches/README.md)准备 `build/vllm-0.31.0.tar.gz`。缺少源码时相应测试会跳过。评测测试仅使用模拟服务。

```bash
python3 -B -m unittest discover -s deploy
VLLM_SOURCE="$PWD/build/vllm-0.31.0.tar.gz" python3 -B -m unittest discover -s patches
python3 -B benchmarks/build.py
GLM_BENCH_PYZ="$PWD/benchmarks/dist/glm53_bench.pyz" python3 -B -m unittest discover -s benchmarks
```

## 来源与许可

适配基于 [vLLM 0.31.0](https://github.com/vllm-project/vllm/tree/v0.31.0) 和 [kill-life 的 SM80 适配](https://gitee.com/kill-life/glm5.3-cybersec-w4a16-vllm-sm80-deploy/tree/main/patches/sm80_v030)。上游组件沿用 [Apache License 2.0](LICENSE)，具体范围和其他贡献见 [NOTICE](NOTICE)。仓库公开供查阅，独立编写的部分暂未另授开源许可。
