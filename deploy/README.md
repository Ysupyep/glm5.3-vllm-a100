# 四节点部署

每台机器运行一个进程组。脚本只管理当前主机上的启动操作，不会自动 SSH、停止旧服务、删除容器、扩容磁盘或更改 Docker 配置。示例只适用于隔离的可信集群。宿主机网络模式要求节点间能互通，分布式端口和原始 API 都应与公网隔离。

## 1. 准备四台机器

- Linux x86-64、Python 3.10+、`ip`、Docker、NVIDIA 驱动与容器工具。每台 8 张 A100，确认 `nvidia-smi` 在宿主机和容器中都可用。
- 使用与本次设置相符的 GLM-5.3 W4A16 权重。配置需含 `glm_moe_dsa`、78 层和 MTP 预测层。各机在同一绝对路径放置完整权重、索引、分词器与模板。代码检查模型配置、MTP 权重键、分片头和数据长度，还应按来源提供的摘要核实每一份权重。
- 各机准备相同的仓库版本和[重建后的覆盖文件](../patches/README.md)，保持 `build/overlay/vllm/` 目录结构。启动用户需要 Docker 访问权和模型、补丁读取权限。
- 四机分别按摘要拉取对应镜像，确保有足够空间容纳压缩层、解包文件和运行缓存。若采用离线分发，须确保本地 Docker 可按相同摘要解析镜像。

```bash
docker pull vllm/vllm-openai:v0.31.0-ubuntu2404@sha256:3fb023cc987cc7c2bca7ca14c1e0aff5ae06bd9431bf07773731ce7e8a682460
python3 patches/build.py --verify build/overlay
cp -n deploy/cluster.example.json deploy/cluster.local.json
```

从仓库根目录操作。编辑 `deploy/cluster.local.json`，将四个示例地址替换为内网 IPv4，按 rank 0 至 3 排列。各节点 `iface` 用 IP 所在的实际网卡名。支持 `gpus` 和 `cdi` 两种 GPU 透传方式，按每台主机的实际测试结果选择。配置内不需要密码或私钥。

默认 `api_host` 为 `127.0.0.1`。若要供其他服务器访问，可改为 rank 0 的内网地址，同时自行配置网关鉴权、传输加密和访问控制。该部署入口未设置 API 密钥。主节点 API 端口为 8000，分布式协调端口为 29630，通信后端还可能使用其他端口。

## 2. 逐台预检并启动

下面用 rank 0 举例。每台把 `RANK` 设为自己的序号，先在全部节点完成预检。`plan` 打印的底层命令用于检查参数，直接执行它会跳过启动保护。

```bash
RANK=0
python3 deploy/node.py plan --config deploy/cluster.local.json --rank "$RANK"
python3 deploy/node.py preflight --config deploy/cluster.local.json --rank "$RANK"
```

预检会启动几个临时容器，不加载模型。先用无 GPU 容器完成首次解包（最长 1,200 秒），再检查镜像原始模块，再核对 11 个只读挂载文件的 SHA-256 和语法，最后核对 GPU UUID。预检允许显存正在使用的情况并打印警告。启动会重新检查，任何一张卡已用超过 1,024 MiB 都将阻止本机启动。显存空闲后，启动流程还会通过 PyTorch 检查 8 张 SM80 卡，导入 Triton、MTP 和 PP4 调度模块。请提前预约测试窗口，确认四机资源、同名容器和端口都空闲。

四台终端提前就绪，先在主节点执行下行，然后尽快在三台从节点执行同一行。保持上一步各自的 `RANK` 变量。每条命令仅启动本机，不会等待其他节点完成模型加载。

```bash
python3 deploy/node.py start --config deploy/cluster.local.json --rank "$RANK" --apply
```

## 3. 验证和退出

每台检查启动日志，核对 `GLM53 PP scheduler active`、注意力后端、编译和显存信息。若初始化失败，优先保存四机最早异常，避免单独重启一个阶段。容器 ID 只能证明 Docker 接受了请求。

```bash
docker logs --tail 100 -f glm53-a100-v031
```

在主节点检查实际监听地址。下例适用于默认回环地址。最后一条会发出真实推理请求，仅在已确认可测试时执行。

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/version
curl -fsS http://127.0.0.1:8000/v1/models
python3 -u benchmarks quick --require-idle
```

计划停机时先暂停流量、等待在途请求结束，确认各机容器确属本次实例并保存日志，再逐台执行 `docker stop --time 120 glm53-a100-v031`。已停止的同名容器会阻止再次创建。重建前先检查并按维护流程处理旧容器。详见[验收与回退](../docs/operations.md)。
