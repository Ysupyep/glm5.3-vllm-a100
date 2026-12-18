"""复测已记录的长文或工具调用样本。只从操作者的命令行读取在线目标。"""
import json
from pathlib import Path
import sys


def configure(subs):
    for kind, title in (("context", "复测单条长文"), ("workflow", "复测一个工具会话")):
        parser = subs.add_parser("replay-" + kind, help=title + "，默认离线", allow_abbrev=False)
        parser.add_argument("folder", type=Path, help="含 summary.json 与 requests.jsonl 的原运行目录")
        parser.add_argument("--request", required=True, type=int, help="原请求编号，工具会话请填写汇总轮编号")
        parser.add_argument("--output-dir", default="~/glm53-bench-results", help="生成新的结果子目录")
        parser.add_argument("--run", action="store_true", help="显式同意向指定目标发送复测请求")
        parser.add_argument("--base-url", help="在线复测必填，须与原目标一致")
        parser.add_argument("--model", default="glm-5.3", help="在线复测模型名，须与原模型一致")
        if kind == "context":
            parser.add_argument("--output", type=int, default=4096, help="长文复测输出上限，默认 4096")


def load(opt):
    import runner

    folder = opt.folder.expanduser()
    kind = opt.scenario.removeprefix("replay-")
    args = runner.cli().parse_args([kind, "--require-idle"])
    if opt.run and not opt.base_url:
        raise ValueError("在线复测必须显式指定 --base-url")
    data = json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    cfg = data["config"]
    if cfg["scenario"] not in (kind, "quick"):
        raise ValueError("原始运行场景不匹配")
    if opt.run:
        args.base_url, args.model = opt.base_url, opt.model
        if args.base_url != cfg["base_url"] or args.model != cfg["model"]:
            raise ValueError("请核对原服务地址和模型名，未发送请求")
    # Never import a path, executable, endpoint or credential from an archived report.
    args.output_dir = opt.output_dir
    args.max_model_len = cfg["max_model_len"]
    if type(args.max_model_len) is not int:
        raise ValueError("无效的模型窗口")
    with (folder/"requests.jsonl").open(encoding="utf-8") as f:
        selected = [r for r in map(json.loads, f) if r["id"] == opt.request]
    if len(selected) != 1 or selected[0].get("scenario") != kind:
        raise ValueError("无法唯一定位原始请求，请核对场景和编号")
    return args, cfg, selected[0]


def main(opt):
    import replay_context
    import replay_workflow

    try:
        args, cfg, row = load(opt)
        if args.scenario == "context":
            task = replay_context.prepare(args, cfg, row, opt.output)
            execute = replay_context.replay
        else:
            task = replay_workflow.load_case(args, cfg, row)
            replay_workflow.show_answer(task[2])
            print("原会话", row["wf_session"], "原错误字段", json.dumps(row.get("wf_wrong_fields", [])))
            execute = replay_workflow.execute
        if not opt.run:
            print("仅核对本地样本，未发送请求。")
            return 0
        print(f"复测目标 {args.base_url}，模型 {args.model}，开始空闲检查")
        return execute(*task)
    except KeyboardInterrupt:
        print("操作员中止", file=sys.stderr)
        return 130
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, AttributeError, OverflowError) as exc:
        print("复测停止", exc, file=sys.stderr)
        return 2
