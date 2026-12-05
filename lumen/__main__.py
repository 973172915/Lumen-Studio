"""lumen CLI：list / run。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .engine.comfy_client import ComfyClient
from .engine.registry import load_workflow
from .engine.runner import run
from .engine.schema import ParamError

WORKFLOW_DIR = Path("lumen/workflows")


def _load_all() -> dict:
    found: dict = {}
    for path in sorted(WORKFLOW_DIR.glob("*.yaml")):
        wf = load_workflow(path)
        found[wf.id] = wf
        found[path.stem] = wf  # 也允许用文件名
    return found


def cmd_list(_args) -> int:
    seen = {}
    for key, wf in _load_all().items():
        if key == wf.id:
            seen[wf.id] = wf
    if not seen:
        print("没有找到任何 manifest")
        return 1
    for wf in seen.values():
        print(f"{wf.ref:26} {wf.display:8} 预估 {wf.estimate.get('seconds', '?')}s")
    return 0


def cmd_run(args) -> int:
    wfs = _load_all()
    workflow = wfs.get(args.workflow)
    if workflow is None:
        print(f"没有这个工作流：{args.workflow}；可用：{sorted({w.id for w in wfs.values()})}")
        return 2

    overrides = {}
    for item in args.param:
        key, sep, value = item.partition("=")
        if not sep:
            print(f"--param 需要 k=v 形式，收到 {item!r}")
            return 2
        overrides[key] = value

    client = ComfyClient(base_url=args.comfy, job_timeout_s=args.timeout)
    mask = Path(args.mask) if args.mask else None
    try:
        trace, dest = run(
            client, workflow, Path(args.image), overrides, Path(args.out),
            seed=args.seed, mask=mask,
        )
    except ParamError as exc:
        print(f"参数错误：{exc}")
        return 2
    except ValueError as exc:
        print(f"输入错误：{exc}")
        return 2

    trace_path = trace.save(Path(args.out) / f"{trace.job_id}.trace.json")
    total = sum(s["ms"] for s in trace.stages) / 1000

    if trace.outcome == "ok":
        print(f"出图   : {dest}")
        arts = trace.artifacts or {}
        if arts.get("idphoto"):
            print(f"证件照 : {arts['idphoto']}")
            rep = arts.get("compliance") or {}
            verdict = "通过" if rep.get("passed") else "未通过"
            print(f"合规   : {rep.get('score', '?')} 分（{verdict}）")
            for f in rep.get("findings", []):
                print(f"   {'OK ' if f['passed'] else '!! '}{f['name']}: {f['detail']}")
        if arts.get("sheet"):
            print(f"相纸   : {arts['sheet']}")
        print(f"耗时   : {total:.1f}s")
        print(f"trace  : {trace_path}")
        return 0

    print(f"失败   : [{trace.error_class}] {trace.error}")
    if trace.error_class == "input_rejected":
        gate = (trace.artifacts or {}).get("preflight") or {}
        if gate.get("reason"):
            print(f"建议   : {gate['reason']}")
            for f in gate.get("findings", []):
                print(f"   {'OK ' if f['passed'] else '!! '}{f['name']}: {f['detail']}")
    print(f"trace  : {trace_path}")
    return 2 if trace.error_class == "input_rejected" else 1


def cmd_serve(args) -> int:
    try:
        import uvicorn
    except ImportError:
        print("缺依赖：pip install uvicorn fastapi")
        return 2
    from .api.app import create_app

    app = create_app(
        workflow_dir=Path(args.workflow_dir),
        out_dir=Path(args.out),
        db_path=Path(args.db),
        comfy_url=args.comfy,
        timeout_s=args.timeout,
        concurrency=args.concurrency,
    )
    print(f"lumen serve -> http://{args.host}:{args.port}  （Ctrl+C 停止）")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="lumen")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="列出所有工作流").set_defaults(func=cmd_list)

    r = sub.add_parser("run", help="跑一条任务")
    r.add_argument("--workflow", required=True)
    r.add_argument("--image", required=True)
    r.add_argument("--mask", default=None, help="遮罩图（白=要重绘），inpaint 工作流必填")
    r.add_argument("--param", action="append", default=[], help="k=v，可重复")
    r.add_argument("--out", default="out/_out")
    r.add_argument("--comfy", default="http://127.0.0.1:8188")
    r.add_argument("--seed", type=int, default=12345)
    r.add_argument("--timeout", type=float, default=1800)
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("serve", help="启动 HTTP API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--workflow-dir", default="lumen/workflows")
    s.add_argument("--out", default="out/_out")
    s.add_argument("--db", default="out/jobs.sqlite3")
    s.add_argument("--comfy", default="http://127.0.0.1:8188")
    s.add_argument("--timeout", type=float, default=1800)
    s.add_argument("--concurrency", type=int, default=1)
    s.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
