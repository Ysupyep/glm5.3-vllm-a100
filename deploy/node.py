"""GLM-5.3 四机部署。每次仅操作所在主机，默认只打印计划。"""
import argparse
import hashlib
import ipaddress
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "build" / "overlay"
MANIFEST = json.loads((ROOT / "patches" / "manifest.json").read_text("utf-8"))
INDEX = "sha256:3fb023cc987cc7c2bca7ca14c1e0aff5ae06bd9431bf07773731ce7e8a682460"
IMAGE = "vllm/vllm-openai:v0.31.0-ubuntu2404@" + INDEX
PACKAGE = "/usr/local/lib/python3.12/dist-packages"
MODEL = "/models/GLM-5.3"
NAME = "glm53-a100-v031"
GPU = {
    "gpus": ["--gpus", "all"],
    "cdi": ["--runtime=runc", "--device=nvidia.com/gpu=all", "-e", "NVIDIA_VISIBLE_DEVICES=void"],
}
SCHEDULER = "vllm.v1.core.sched.glm53_pp_scheduler.Glm53PPScheduler"
QUERY = ["--query-gpu=uuid,name,memory.total,memory.used", "--format=csv,noheader,nounits"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def config(path):
    data = json.loads(path.read_text("utf-8"))
    hosts = data["nodes"]
    require(len(hosts) == 4, "需要按 rank 排列的四个节点")
    addresses = [ipaddress.IPv4Address(h["ip"]) for h in hosts]
    require(len(set(addresses)) == 4, "节点地址重复")
    for host, ip in zip(hosts, addresses):
        require(not (ip.is_loopback or ip.is_multicast or ip.is_unspecified or ip.is_reserved),
                f"无效通信地址 {ip}")
        require(re.fullmatch(r"[a-zA-Z0-9_.:-]{1,15}", host["iface"]), "请填写具体的网卡名")
        require(host["gpu"] in GPU, "gpu 选择 gpus 或 cdi")
    require(data["api_host"] in ("127.0.0.1", hosts[0]["ip"]), "只允许监听回环或主节点地址")
    model = PurePosixPath(data["model_dir"])
    require(model.is_absolute() and len(model.parts) >= 3 and ".." not in model.parts
            and not any(c in str(model) for c in ',\n\r"'), "请指定独立的绝对权重目录")
    return data


def bind(src, dst):
    require(not any(c in str(src) for c in ',\n\r"'), "挂载路径不能含逗号、双引号或换行")
    return ["--mount", f"type=bind,src={src},dst={dst},readonly"]


def overlays():
    return [item for rel in MANIFEST["overlay"]
            for item in bind(OVERLAY / rel, f"{PACKAGE}/{rel}")]


def launch(data, rank):
    node = data["nodes"][rank]
    iface = node["iface"]
    env = {
        "VLLM_HOST_IP": node["ip"], "VLLM_PP_LAYER_PARTITION": "18,20,20,20",
        "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_NO_USAGE_STATS": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "PYTHONPYCACHEPREFIX": "/tmp/glm53pycache",
        "NCCL_SOCKET_IFNAME": "=" + iface, "GLOO_SOCKET_IFNAME": iface,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    endpoint = ["--headless"] if rank else ["--host", data["api_host"], "--port", "8000"]
    return [
        "docker", "run", "-d", "--pull=never", "--name", NAME,
        "--label", f"glm53.a100.rank={rank}", "--network", "host", "--shm-size=16g",
        *GPU[node["gpu"]], *bind(data["model_dir"], MODEL), *overlays(),
        *(part for key, value in env.items() for part in ("-e", f"{key}={value}")),
        "--entrypoint", "vllm", IMAGE, "serve", MODEL, "--served-model-name", "glm-5.3",
        "--node-rank", str(rank), "--tensor-parallel-size", "8", "--pipeline-parallel-size", "4",
        "--distributed-executor-backend", "mp", "--nnodes", "4",
        "--master-addr", data["nodes"][0]["ip"], "--master-port", "29630",
        "--max-model-len", "524288", "--max-num-seqs", "32",
        "--max-num-batched-tokens", "2048", "--gpu-memory-utilization", "0.85",
        "--enable-chunked-prefill", "--enable-prefix-caching",
        "--dtype", "bfloat16", "--kv-cache-dtype", "auto",
        "--attention-config", '{"sparse_mla_force_mqa":true}',
        "--disable-custom-all-reduce", "--no-async-scheduling",
        "--speculative-config", '{"method":"mtp","num_speculative_tokens":2}',
        "--enable-auto-tool-choice", "--tool-call-parser", "glm47", "--reasoning-parser", "glm45",
        *endpoint, "--scheduler-cls", SCHEDULER,
    ]


def run(*cmd, timeout=300):
    return subprocess.run(cmd, check=True, timeout=timeout, stdout=subprocess.PIPE,
                          encoding="utf-8").stdout.strip()


def gpu_info(output):
    cards = {}
    for row in output.splitlines():
        uuid, name, total, used = (v.strip() for v in row.split(","))
        require(uuid.startswith("GPU-") and "A100" in name and int(total) >= 39000,
                "需要 A100 40 GB 或以上")
        require(uuid not in cards, "GPU UUID 重复")
        cards[uuid] = int(used)
    require(len(cards) == 8, "每节点需要八张可见 GPU")
    return cards


def check_model(root):
    meta = json.loads((root / "config.json").read_text("utf-8"))
    meta = meta.get("text_config") or meta
    require(meta["model_type"] == "glm_moe_dsa" and meta["num_hidden_layers"] == 78
            and meta["num_nextn_predict_layers"] > 0, "模型结构或预测层不匹配")
    index = json.loads((root / "model.safetensors.index.json").read_text("utf-8"))
    weights = index["weight_map"]
    mtp = {"model.layers.78." + name + ".weight"
           for name in ("eh_proj", "enorm", "hnorm", "shared_head.norm")}
    require(mtp.issubset(weights), "第 78 层 MTP 权重索引不全")
    names = set(weights.values())
    total = on_disk = 0
    for rel in names:
        require(re.fullmatch(r"[\w.-]+\.safetensors", rel), "非法分片文件名")
        p = root / rel
        require(p.resolve().is_relative_to(root.resolve()) and p.is_file(),
                f"权重分片缺失或在挂载范围外 {rel}")
        size = p.stat().st_size
        with p.open("rb") as fh:
            length = int.from_bytes(fh.read(8), "little")
            require(0 < length < min(size - 8, 100_000_000), f"无效分片头 {rel}")
            tensors = json.loads(fh.read(length))
        offsets = [v["data_offsets"] for k, v in tensors.items() if k != "__metadata__"]
        payload = size - length - 8
        require(offsets and all(0 <= a <= b <= payload for a, b in offsets)
                and max(b for a, b in offsets) == payload, f"分片数据长度异常 {rel}")
        require(all(k in tensors for k in mtp if weights[k] == rel), f"MTP 张量缺失 {rel}")
        on_disk += size
        total += payload
    require(int(index["metadata"]["total_size"]) in (total, on_disk), "权重分片总长度与索引不符")
    print(f"权重分片 {len(names)} 个，数据共 {total / 2**30:.2f} GiB，未逐字节校验权重", flush=True)


# 在隔离容器中直接读取包路径，避免导入 CUDA 或模型。
VERIFY = """
from pathlib import Path
import hashlib, importlib.metadata, importlib.util, json, sys
root = Path(sys.argv[1])
if importlib.metadata.version('vllm').split('+')[0] != '0.31.0':
    sys.exit('vLLM version mismatch')
if Path(importlib.util.find_spec('vllm').origin).parent != root / 'vllm':
    sys.exit('unexpected vLLM package path')
for rel, digest in json.loads(sys.argv[2]).items():
    p = root / rel
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        sys.exit('SHA-256 mismatch: ' + rel)
    compile(p.read_bytes(), rel, 'exec')
for rel in json.loads(sys.argv[3]):
    if (root / rel).exists():
        sys.exit('unexpected existing module: ' + rel)
"""


CUDA_CHECK = """
import torch
if torch.cuda.device_count() != 8 or any(
        torch.cuda.get_device_capability(i) != (8, 0) for i in range(8)):
    raise RuntimeError("expected 8 SM80 GPUs")
from vllm.models.deepseek_v32 import DeepseekV32MTP, GlmMoeDsaForCausalLM
from vllm.v1.attention.backends.mla.triton_mla_sparse import TritonMLASparseBackend as backend
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.core.sched.glm53_pp_scheduler import Glm53PPScheduler
from vllm.v1.core.sched.scheduler import Scheduler
if not (AttentionBackendEnum.TRITON_MLA_SPARSE.get_class() is backend
        and backend.get_supported_kernel_block_sizes(kv_cache_spec=None)[0].base == 64
        and backend.get_builder_cls()._cudagraph_support.name == 'UNIFORM_BATCH'
        and issubclass(Glm53PPScheduler, Scheduler)
        and GlmMoeDsaForCausalLM.__module__.endswith('deepseek_v2')
        and DeepseekV32MTP.__module__.endswith('deepseek_mtp')
        and any(cls.__name__ == 'SupportsPP' for cls in DeepseekV32MTP.__mro__)):
    raise RuntimeError("SM80, PP4 or MTP import mismatch")
print("SM80 x8, PyTorch", torch.__version__, "CUDA", torch.version.cuda)
"""


def preflight(data, rank, starting=False):
    node = data["nodes"][rank]
    for host in data["nodes"]:
        ip = ipaddress.IPv4Address(host["ip"])
        require(any(ip in ipaddress.ip_network(net) for net in
                    ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")),
                "执行前请把示例地址替换为各节点的私网 IPv4")
    interfaces = json.loads(run("ip", "-j", "-4", "addr", "show", "dev", node["iface"]))
    require(any(a["local"] == node["ip"] for i in interfaces for a in i["addr_info"]),
            "该 rank 的 IP 和网卡与本机不符")
    print(f"[rank {rank}] 1/4 检查模型目录和补丁", flush=True)
    check_model(Path(data["model_dir"]))
    for rel, sha in MANIFEST["overlay"].items():
        require(hashlib.sha256((OVERLAY / rel).read_bytes()).hexdigest() == sha,
                f"请重新构建补丁 {rel}")
    test = ["docker", "run", "--rm", "--pull=never", "--network", "none"]
    print("2/4 无 GPU 首次解包（限时 1200 秒），检查镜像原始模块", flush=True)
    run(*test, "--runtime=runc", "-e", "NVIDIA_VISIBLE_DEVICES=void",
        "--entrypoint", "/bin/true", IMAGE, timeout=1200)
    extra = sorted(set(MANIFEST["overlay"]) - set(MANIFEST["base"]))
    run(*test, "--entrypoint", "python3", IMAGE, "-c", VERIFY, PACKAGE,
        json.dumps(MANIFEST["base"]), json.dumps(extra))
    print("3/4 核对容器内的只读补丁及 Python 语法", flush=True)
    run(*test, *overlays(), "--entrypoint", "python3", IMAGE, "-c", VERIFY,
        PACKAGE, json.dumps(MANIFEST["overlay"]), "[]")
    print("4/4 对比宿主机和容器的八张 GPU", flush=True)
    cards = gpu_info(run("nvidia-smi", *QUERY))
    visible = gpu_info(run(*test, *GPU[node["gpu"]], "--entrypoint", "nvidia-smi", IMAGE, *QUERY))
    require(cards.keys() == visible.keys(), "容器 GPU UUID 与宿主机不一致")
    busy = max(max(cards.values()), max(visible.values())) > 1024
    if busy:
        print("存在显存已用超过 1024 MiB 的 GPU，禁止启动")
    if starting:
        require(not busy, "请先确认 GPU 空闲")
        print("启动前检查 CUDA、Triton、PP4 和 MTP 模块", flush=True)
        print(run(*test, *GPU[node["gpu"]], *overlays(), "-e", "HF_HUB_OFFLINE=1",
                  "-e", "VLLM_NO_USAGE_STATS=1", "-e", "VLLM_USE_V2_MODEL_RUNNER=1",
                  "-e", "PYTHONPYCACHEPREFIX=/tmp/glm53pycache",
                  "--entrypoint", "python3", IMAGE, "-B", "-c", CUDA_CHECK))
        if rank == 0:
            for addr in [(node["ip"], 29630), (data["api_host"], 8000)]:
                with socket.socket() as sock:
                    sock.bind(addr)
    print("节点预检完成。跨机通信和实际推理仍需验证。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "preflight", "start"], nargs="?", default="plan")
    parser.add_argument("--config", type=Path, default=ROOT / "deploy" / "cluster.example.json")
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    parser.add_argument("--apply", action="store_true", help="确认在当前主机启动一个节点")
    args = parser.parse_args()
    if args.apply != (args.action == "start"):
        parser.error("只有 start 需要同时指定 --apply")
    try:
        data = config(args.config)
        cmd = launch(data, args.rank)
        if args.action == "plan":
            print(shlex.join(cmd))
            return 0
        preflight(data, args.rank, args.apply)
        if args.apply:
            print("已提交容器启动，等待四机就绪", run(*cmd))
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"操作失败 {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
