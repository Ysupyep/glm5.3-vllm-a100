"""从 vLLM v0.31.0 的 12 个原版文件离线生成 11 个独立的挂载文件。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tarfile
import tempfile


HERE = Path(__file__).resolve().parent
HUNK = re.compile(rb"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest():
    data = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    base, overlay, diffs = data["base"], data["overlay"], data["diffs"]
    require(data["version"] == "0.31.0" and (len(base), len(overlay), len(diffs)) == (12, 11, 7)
            and base.keys() & overlay.keys() == diffs.keys(), "清单版本或文件集合不符")
    for group in (base, overlay, diffs):
        for path, digest in group.items():
            require(re.fullmatch(r"vllm/(?:[\w]+/)*[\w]+\.py", path, re.ASCII)
                    and re.fullmatch(r"[a-f0-9]{64}", digest), "清单路径或 SHA-256 字段不合法")
    return data


def checked(raw, digest, label):
    require(sha256(raw).hexdigest() == digest, f"SHA-256 不符，请核对版本和 LF 换行符。文件 {label}")
    return raw


def read_base(source, meta):
    """仅读取清单中的源文件，不执行源代码，不展开压缩包。"""
    wanted = meta["base"]
    additions = meta["overlay"].keys() - wanted.keys()
    if source.is_dir():
        for key in additions:
            path = source / key
            require(not path.exists() and not path.is_symlink(), f"源码中已有新增模块 {key}")
        return {key: checked((source / key).read_bytes(), digest, key)
                for key, digest in wanted.items()}
    files = {}
    with source.open("rb") as handle:
        digest = sha256()
        for part in iter(lambda: handle.read(2**20), b""):
            digest.update(part)
        require(digest.hexdigest() == meta["archive_sha256"],
                "归档哈希不符。如上游重新打包，请独立确认来源并改用原版源码目录。")
        handle.seek(0)
        with tarfile.open(fileobj=handle, mode="r|gz") as archive:
            for entry in archive:
                prefix = "vllm-0.31.0/"
                if not entry.name.startswith(prefix):
                    continue
                key = entry.name[len(prefix):]
                require(key not in additions, f"归档中已有新增模块 {key}")
                if key in wanted:
                    require(entry.isfile() and key not in files, f"归档条目异常 {key}")
                    files[key] = checked(archive.extractfile(entry).read(), wanted[key], key)
    require(files.keys() == wanted.keys(), "上游源码归档不完整")
    return files


def apply_diff(base, delta, path):
    """只接受仓库内的单文件 unified diff。逐行精确核对，无偏移或模糊匹配。"""
    before = base.splitlines(keepends=True)
    lines = delta.splitlines(keepends=True)
    require(lines[:2] == [f"--- a/{path}\n".encode(), f"+++ b/{path}\n".encode()],
            f"补丁路径不符 {path}")
    output = []
    pos = 0
    idx = 2
    while idx < len(lines):
        match = HUNK.fullmatch(lines[idx])
        require(match, f"补丁块头无效 {path}")
        start, count, new_start, new_count = (int(v or b"1") for v in match.groups())
        old = start - int(count != 0)
        require(pos <= old <= len(before), f"原始行号越界 {path}")
        output.extend(before[pos:old])
        pos = old
        begin = len(output)
        require(begin == new_start - int(new_count != 0), f"目标行号不符 {path}")
        idx += 1
        while idx < len(lines) and not lines[idx].startswith(b"@@ "):
            flag, body = lines[idx][:1], lines[idx][1:]
            require(flag in (b" ", b"+", b"-"), f"补丁标记无效 {path}")
            if flag != b"+":
                require(pos < len(before) and before[pos] == body, f"上下文不符 {path}，第 {pos+1} 行")
                pos += 1
            if flag != b"-":
                output.append(body)
            idx += 1
        require(pos-old == count and len(output)-begin == new_count, f"补丁行数不符 {path}")
    output.extend(before[pos:])
    return b"".join(output)


def generate(source, meta):
    base = read_base(source, meta)
    result = {}
    for key, digest in meta["overlay"].items():
        if key in meta["diffs"]:
            path = HERE / "changes" / (key + ".diff")
            delta = checked(path.read_bytes(), meta["diffs"][key], path.name)
            raw = apply_diff(base[key], delta, key)
        else:
            raw = (HERE / "new" / key).read_bytes()
        result[key] = checked(raw, digest, key)
        compile(raw, key, "exec")
    return result


def verify(folder, meta):
    require(folder.is_dir() and not folder.is_symlink(), "请提供已生成的挂载目录")
    actual = set()
    for path in folder.rglob("*"):
        require(not path.is_symlink(), f"目录中发现符号链接 {path}")
        if not path.is_dir():
            require(path.is_file(), f"挂载文件类型异常 {path}")
            actual.add(path.relative_to(folder).as_posix())
    require(actual == meta["overlay"].keys(), "挂载文件集合不符，请使用单独的挂载目录")
    for key, digest in meta["overlay"].items():
        raw = checked((folder / key).read_bytes(), digest, key)
        compile(raw, key, "exec")


def build(source, output, meta):
    require(not output.exists() and not output.is_symlink(), f"输出目录已存在，请选择新路径 {output}")
    if source.is_dir():
        require(source.resolve() not in output.resolve().parents, "请将挂载目录放在上游源码目录之外")
    files = generate(source, meta)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".overlay-") as work:
        tree = Path(work) / "tree"
        for key, blob in files.items():
            path = tree / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
        verify(tree, meta)
        require(not output.exists() and not output.is_symlink(), "目标目录已被占用")
        tree.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--source", type=Path, help="含 vllm/ 的上游源码根目录，或原版 .tar.gz")
    action.add_argument("--verify", type=Path, help="仅校验已有挂载目录")
    parser.add_argument("--output", type=Path, help="新建的挂载目录，不能已存在")
    args = parser.parse_args(argv)
    if bool(args.source) != bool(args.output):
        parser.error("--source 与 --output 需要一起使用，--verify 需单独使用")
    try:
        meta = manifest()
        if args.verify:
            verify(args.verify, meta)
            print(f"11 个文件的 SHA-256 和语法校验通过，目录 {args.verify}")
        else:
            build(args.source, args.output, meta)
            print(f"12 个原版文件校验通过，已生成并校验 11 个挂载文件，目录 {args.output}")
        return 0
    except (OSError, ValueError, TypeError, KeyError, SyntaxError, tarfile.TarError) as exc:
        print(f"校验或构建失败，{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
