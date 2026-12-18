"""只将运行所需源码打包成单文件 zipapp。"""
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
APP = HERE / "dist" / "glm53_bench.pyz"
RUNTIME = ("__main__.py", "runner.py", "transport.py", "telemetry.py", "report.py", "capacity.py",
           "prefix.py", "context.py", "workflow.py", "replay.py", "replay_context.py", "replay_workflow.py")


def create(output, names):
    inputs = {name:(HERE / name).read_bytes() for name in names}
    for name, data in inputs.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    with ZipFile(output, "w") as archive:
        for name, data in inputs.items():
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    with ZipFile(output) as archive:
        if archive.testzip() or any(archive.read(n) != data for n, data in inputs.items()):
            raise RuntimeError("打包校验失败")
    print(output.name, hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    APP.parent.mkdir(exist_ok=True)
    create(APP, RUNTIME)
