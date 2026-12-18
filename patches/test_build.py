"""Offline integrity checks. Set VLLM_SOURCE for integration with upstream v0.31.0."""

import ast
import copy
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sm80_build", HERE / "build.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
SOURCE = os.environ.get("VLLM_SOURCE")


class Package(unittest.TestCase):
    def test_checked_in_files(self):
        meta = builder.manifest()
        for path, digest in meta["overlay"].items():
            with self.subTest(path=path):
                if path in meta["diffs"]:
                    raw = (HERE / "changes" / (path + ".diff")).read_bytes()
                    builder.checked(raw, meta["diffs"][path], path)
                    self.assertIn(b"\n@@ ", raw)
                else:
                    checked = builder.checked((HERE / "new" / path).read_bytes(), digest, path)
                    compile(checked, path, "exec")

    def test_reject_unsafe_paths(self):
        meta = builder.manifest()
        for path in ("../path.py", "vllm//oops.py", "vllm/sub/../oops.py", "vllm/sub\\oops.py"):
            with self.subTest(path=path):
                changed = copy.deepcopy(meta)
                changed["base"][path] = changed["base"].pop("vllm/engine/arg_utils.py")
                with patch.object(builder.json, "loads", return_value=changed):
                    with self.assertRaises(ValueError):
                        builder.manifest()

    def test_exact_unified_diff(self):
        src = b"a\nb\nc\nd\n"
        delta = (b"--- a/sample.py\n+++ b/sample.py\n"
                 b"@@ -1,2 +1,3 @@\n a\n-b\n+x\n+y\n"
                 b"@@ -4 +5 @@\n-d\n+w\n")
        self.assertEqual(builder.apply_diff(src, delta, "sample.py"), b"a\nx\ny\nc\nw\n")
        for invalid in (delta.replace(b"-b", b"-c"), delta.replace(b"+1,3", b"+1,4"),
                        delta.replace(b"+5", b"+6"), delta.replace(b"a/sample", b"a/wrong")):
            with self.subTest(delta=invalid), self.assertRaises(ValueError):
                builder.apply_diff(src, invalid, "sample.py")

    def test_reject_missing_tampered_or_extra(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            meta = {"overlay": {"example.py": builder.sha256(b"x=4\n").hexdigest()}}
            with self.assertRaises(ValueError):
                builder.verify(folder, meta)
            p = folder / "example.py"
            p.write_bytes(b"x=4\n")
            builder.verify(folder, meta)
            p.write_bytes(b"x=5\n")
            with self.assertRaises(ValueError):
                builder.verify(folder, meta)
            p.write_bytes(b"x=4\n")
            (folder / "extra").touch()
            with self.assertRaises(ValueError):
                builder.verify(folder, meta)

    def test_invalid_source_and_existing_output(self):
        meta = builder.manifest()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dest = folder / "overlay"
            archive = folder / "archive.tar.gz"
            archive.write_bytes(b"not upstream")
            with self.assertRaisesRegex(ValueError, "哈希"):
                builder.build(archive, dest, meta)
            self.assertFalse(dest.exists())
            src = folder / "source"
            key = next(iter(meta["base"]))
            path = src / key
            path.parent.mkdir(parents=True)
            path.write_bytes(b"x\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                builder.build(src, dest, meta)
            self.assertFalse(dest.exists())
            with self.assertRaisesRegex(ValueError, "源码目录之外"):
                builder.build(src, src / "overlay", meta)
            dest.mkdir()
            (dest / "keep").write_bytes(b"preserve")
            with self.assertRaisesRegex(ValueError, "已存在"):
                builder.build(src, dest, meta)
            self.assertEqual((dest / "keep").read_bytes(), b"preserve")

    @unittest.skipUnless(SOURCE, "set VLLM_SOURCE to a v0.31.0 directory or verified release archive")
    def test_real_inputs(self):
        meta = builder.manifest()
        source = Path(SOURCE).expanduser()
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / "out"
            builder.build(source, tree, meta)
            builder.verify(tree, meta)
            self.assertEqual(len(list(tree.rglob("*.py"))), 11)
            module = ast.parse(builder.read_base(source, meta)["vllm/v1/core/sched/scheduler.py"])
            scheduler = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
            hooks = [f for f in scheduler.body if getattr(f, "name", "") == "_update_after_schedule"]
            self.assertEqual(len(hooks), 1)
            self.assertEqual([arg.arg for arg in hooks[0].args.args], ["self", "scheduler_output"])
            refs = [n.ctx for n in ast.walk(scheduler)
                    if isinstance(n, ast.Attribute) and n.attr == "next_decode_eligible_step"]
            self.assertTrue(refs)
            self.assertTrue(all(isinstance(ctx, ast.Load) for ctx in refs))


if __name__ == "__main__":
    unittest.main()
