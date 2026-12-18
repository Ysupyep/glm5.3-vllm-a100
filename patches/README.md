# 从 vLLM 0.31.0 重建 SM80 与 PP4 补丁

这套补丁对应 A100（SM80）上的 GLM-5.3，使用 vLLM 0.31.0、V2 model runner、同步调度、PP4 和 MTP 两个草稿位置。构建工具仅使用 Python 3.10+ 标准库。构建过程中不会导入模型、调用 GPU 或访问网络。

## 构建与验证

以下命令在仓库根目录执行。下载一次 [vLLM v0.31.0 源码归档](https://codeload.github.com/vllm-project/vllm/tar.gz/refs/tags/v0.31.0)，将其与本仓库复制到离线环境即可构建。

```bash
mkdir -p build
curl -fL https://codeload.github.com/vllm-project/vllm/tar.gz/refs/tags/v0.31.0 -o build/vllm-0.31.0.tar.gz
python3 patches/build.py --source build/vllm-0.31.0.tar.gz --output build/overlay
python3 patches/build.py --verify build/overlay
```

也可以指定未修改的源码根目录，里面应包含 `vllm/engine/arg_utils.py`。以下为另一种构建方式，选择新输出目录以保留原结果。

```bash
python3 patches/build.py --source /path/to/vllm-0.31.0 --output build/overlay-from-source
```

- 归档方式先核对整个压缩包的 SHA-256，再仅读取清单指定文件。上游重新打包时应先独立核实来源，再通过源码目录构建。
- 目录方式核对 12 个输入文件的 SHA-256，同时确认新增模块没有同名文件。校验范围仅覆盖这些路径，不能替代镜像完整性检查。
- `changes/` 中有 7 份单文件 unified diff，逐行精确应用到原版源码。`new/` 中有 3 个 Triton 模块和 1 个调度器。工具比较全部 11 个产物的 SHA-256，检查 Python 语法，通过后发布新目录。校验值和对应路径见 [manifest.json](manifest.json)。
- 同名输出目录和上游源码树内的输出路径会被拒绝。失败后先查版本、换行符和本地改动，保留原校验值。清单和源码需要来自可信版本。
- 生成树仅包含变更模块。按 `overlay` 字典中的 `vllm/...` 路径，把每个生成文件单独以只读方式挂至镜像中相应的模块路径。若挂载整个 `vllm/`，会遮住未修改的模块。所有节点需使用同一个清单和相同哈希的成品。

## 改动范围

| 组件 | 具体变化 |
|---|---|
| 稀疏 MLA | 在 CUDA 后端选择和枚举中注册 `TRITON_MLA_SPARSE`，适配 0.31.0 的块大小查询签名，补齐共享元数据结构。 |
| 稀疏索引 | 区分 DeepGEMM 包是否存在和设备是否支持其内核。SM80 走 Triton 的 MQA logits 路径，保留 0.31.0 对不齐整批次的填充判断。 |
| 模型选择 | 在低于 SM89 的 CUDA 设备上选择通用模型路径，避免不兼容的 FP8 融合操作。实际验收范围限于上述配置。 |
| PP4 调度 | `Glm53PPScheduler` 先调用原调度器一次，再为已经结束分块预填充的请求设置下一次允许解码的步数。不会提前放宽已有的等待限制。 |

调度类路径为 `vllm.v1.core.sched.glm53_pp_scheduler.Glm53PPScheduler`。它会校验 V2、PP4、同步调度和两个草稿位置。启动时仍应单独核实推测解码方法设置为 `mtp`。构建和离线单元测试只能确认模块能重建及局部行为符合预期，实际部署还要验证四机推理、结构化输出和 MTP 指标。

## 自测

```bash
VLLM_SOURCE=build/vllm-0.31.0.tar.gz python3 -B -m unittest discover -s patches -v
```

传入源码目录同样有效。未设置 `VLLM_SOURCE` 时，跳过依赖外部源码的集成测试，仍检查补丁完整性、错误输入、调度行为和配置约束。

## 上游来源与改动说明

- 原版文件来自 [vllm-project/vllm v0.31.0](https://github.com/vllm-project/vllm/tree/v0.31.0)。项目沿用 [kill-life 的 SM80 v0.30 适配](https://gitee.com/kill-life/glm5.3-cybersec-w4a16-vllm-sm80-deploy/tree/main/patches/sm80_v030) 中的实现，移植到 0.31.0，并保留相应原始注释。部分注释中的 `sm80_v030` 和 A800 描述来源版本及其验证环境。
- Triton 相关贡献见 [vLLM PR #38476](https://github.com/vllm-project/vllm/pull/38476) 及 [PR #47629](https://github.com/vllm-project/vllm/pull/47629)。这里的两个算子文件沿用该适配包，后端新增 `kv_cache_spec` 可选参数。
- 同步调度改动参考 [vLLM issue #52071](https://github.com/vllm-project/vllm/issues/52071) 及 [PR #52179](https://github.com/vllm-project/vllm/pull/52179)，本项目以受配置约束的子类实现，保留上游调度器的计数逻辑。
- 第三方归属和许可见仓库根目录的 [NOTICE](../NOTICE) 和 [LICENSE](../LICENSE)。
