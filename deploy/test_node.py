import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import node


class NodeTest(unittest.TestCase):
    def setUp(self):
        self.data = node.config(node.ROOT / "deploy" / "cluster.example.json")

    def test_all_ranks(self):
        for i, host in enumerate(self.data["nodes"]):
            cmd = node.launch(self.data, i)
            self.assertEqual(cmd[cmd.index("--node-rank") + 1], str(i))
            self.assertEqual("--headless" in cmd, i != 0)
            self.assertEqual("--host" in cmd, i == 0)
            self.assertIn("VLLM_HOST_IP=" + host["ip"], cmd)
            self.assertIn("VLLM_PP_LAYER_PARTITION=18,20,20,20", cmd)
            self.assertNotIn("--enforce-eager", cmd)
            self.assertIn("--no-async-scheduling", cmd)
            self.assertIn(node.SCHEDULER, cmd)
            self.assertEqual(json.loads(cmd[cmd.index("--speculative-config") + 1]),
                             {"method": "mtp", "num_speculative_tokens": 2})
            self.assertEqual("--gpus" in cmd, host["gpu"] == "gpus")
            self.assertEqual("--device=nvidia.com/gpu=all" in cmd, host["gpu"] == "cdi")
            self.assertIn(node.IMAGE, cmd)
            self.assertEqual(cmd.count("--mount"), 12)
            for j, part in enumerate(cmd):
                if part == "--mount":
                    self.assertTrue(cmd[j + 1].endswith(",readonly"))

    def test_example_cannot_start(self):
        with patch.object(node, "run") as run, self.assertRaises(ValueError):
            node.preflight(self.data, 0, True)
        run.assert_not_called()

    def test_unsafe_config(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "config.json"
            for bad in ({"model_dir": "/"}, {"api_host": "0.0.0.0"},
                        {"nodes": self.data["nodes"][:1] * 4}):
                path.write_text(json.dumps(self.data | bad), "utf-8")
                with self.assertRaises(ValueError):
                    node.config(path)

    def test_plan_is_offline(self):
        with patch.object(sys, "argv", ["node.py"]), patch.object(node, "run") as run:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(node.main(), 0)
            self.assertIn("docker run", out.getvalue())
            run.assert_not_called()

    def test_requires_explicit_apply(self):
        with patch.object(sys, "argv", ["node.py", "start"]), patch.object(node, "run") as run:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                node.main()
            run.assert_not_called()

    def test_model_index(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.json").write_text(json.dumps({"text_config": {
                "model_type": "glm_moe_dsa", "num_hidden_layers": 78,
                "num_nextn_predict_layers": 1}}), "utf-8")
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {}}), "utf-8")
            with self.assertRaisesRegex(ValueError, "MTP"):
                node.check_model(root)
            keys = ["model.layers.78." + k + ".weight" for k in
                    ("eh_proj", "enorm", "hnorm", "shared_head.norm")]
            shard = root / "weights.safetensors"
            index.write_text(json.dumps({"weight_map": dict.fromkeys(keys, shard.name),
                                         "metadata": {"total_size": 4}}), "utf-8")
            shard.write_bytes(b"test")
            with self.assertRaisesRegex(ValueError, "分片头"):
                node.check_model(root)
            raw = json.dumps({k: {"data_offsets": [i, i+1], "shape": [1], "dtype": "U8"}
                              for i, k in enumerate(keys)}).encode()
            payload = len(raw).to_bytes(8, "little") + raw + b"test"
            shard.write_bytes(payload[:-1])
            with self.assertRaisesRegex(ValueError, "数据长度"):
                node.check_model(root)
            shard.write_bytes(payload)
            node.check_model(root)

    def test_start_checks_gpu_modules_and_unpack_timeout(self):
        cards = "\n".join(f"GPU-{i}, NVIDIA A100, 40960, 0" for i in range(8))
        for i, host in enumerate(self.data["nodes"]):
            host["ip"] = f"10.0.0.{i + 1}"
        info = json.dumps([{"addr_info": [{"local": self.data["nodes"][1]["ip"]}]}])
        with patch.object(node, "MANIFEST", {"base": {}, "overlay": {}}), \
                patch.object(node, "check_model"), \
                patch.object(node, "run", side_effect=[info, "", "", "", cards, cards, "ok"]) as run:
            node.preflight(self.data, 1, True)
        self.assertEqual(run.call_args_list[1].kwargs["timeout"], 1200)
        self.assertIn("/bin/true", run.call_args_list[1].args)
        self.assertIn(node.CUDA_CHECK, run.call_args.args)
        for code in [node.VERIFY, node.CUDA_CHECK]:
            compile(code, "container-check", "exec")

    def test_gpu_validation(self):
        cards = [f"GPU-{i}, NVIDIA A100, 40960, 512" for i in range(8)]
        self.assertEqual(len(node.gpu_info("\n".join(cards))), 8)
        for rows in (cards[1:], cards[:7] + [cards[0]], [s.replace("A100", "A10") for s in cards]):
            with self.assertRaises(ValueError):
                node.gpu_info("\n".join(rows))

    def test_busy_and_mismatched_gpu_guards(self):
        cards = "\n".join(f"GPU-{i}, NVIDIA A100, 40960, 2048" for i in range(8))
        for i, host in enumerate(self.data["nodes"]):
            host["ip"] = f"10.0.0.{i + 1}"
        info = json.dumps([{"addr_info": [{"local": self.data["nodes"][0]["ip"]}]}])
        for visible, error in [(cards, "空闲"), (cards.replace("GPU-0", "GPU-Z"), "UUID")]:
            with patch.object(node, "MANIFEST", {"base": {}, "overlay": {}}), \
                    patch.object(node, "check_model"), \
                    patch.object(node, "run", side_effect=[info, "", "", "", cards, visible]), \
                    self.assertRaisesRegex(ValueError, error):
                node.preflight(self.data, 0, True)
