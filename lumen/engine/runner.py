"""跑一条任务：参数校验 -> 上传 -> 打补丁 -> 执行 -> 下载 -> trace。"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .comfy_client import ComfyClient
from .schema import resolve

POSITIVE = (
    "professional portrait photo, natural skin texture, soft daylight, 85mm lens, "
    "sharp eyes, clean background, style:{style}"
)
NEGATIVE = "blurry, deformed face, extra fingers, watermark, text, plastic skin, over-smoothed"


@dataclass
class Trace:
    """一次任务的执行记录：这是"失败可归因"的最小载体。"""

    job_id: str
    workflow: str
    params: dict
    seed: int
    stages: list = field(default_factory=list)
    outcome: str = "running"
    error_class: str | None = None
    error: str | None = None

    def stage(self, name: str, ms: float, **extra) -> None:
        self.stages.append({"name": name, "ms": round(ms, 1), **extra})

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def patch_graph(
    graph: dict,
    *,
    image_name: str,
    ckpt: str,
    positive: str,
    negative: str,
    seed: int,
    steps: int,
    cfg: float,
    denoise: float,
) -> str:
    """按 class_type / 标题打补丁，返回 SaveImage 的节点 id。

    不按节点 id 打补丁：ComfyUI 里连出来的图，id 是随机的（你那张是 1,2,3,4,5,7,8,9,10）。
    """

    def by_class(name: str) -> str:
        hits = [nid for nid, node in graph.items() if node.get("class_type") == name]
        if not hits:
            raise ValueError(f"图里没有 {name} 节点")
        return hits[0]

    def by_title(title: str) -> str:
        hits = [
            nid
            for nid, node in graph.items()
            if (node.get("_meta") or {}).get("title") == title
        ]
        if not hits:
            raise ValueError(f"图里没有标题为 {title!r} 的节点（右键改标题）")
        return hits[0]

    graph[by_class("CheckpointLoaderSimple")]["inputs"]["ckpt_name"] = ckpt
    graph[by_class("LoadImage")]["inputs"]["image"] = image_name
    graph[by_title("positive")]["inputs"]["text"] = positive
    graph[by_title("negative")]["inputs"]["text"] = negative

    graph[by_class("KSampler")]["inputs"].update(seed=seed, steps=steps, cfg=cfg, denoise=denoise)
    return by_class("SaveImage")


def _classify(exc: Exception) -> str:
    """把异常归到一个可统计的类别里——线上排查全靠这个字段。"""
    msg = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, FileNotFoundError):
        return "config_error"
    if "Unavailable" in msg or "不可用" in msg:
        return "backend_down"
    if any(k in msg for k in ("无法连接", "10061", "ConnectError", "Connection refused", "ConnectionError")):
        return "backend_down"
    if "超时" in msg or "timeout" in msg.lower():
        return "timeout"
    if "ckpt" in msg or "模型" in msg:
        return "model_missing"
    return "backend_error"


def run(
    client: ComfyClient,
    workflow,
    image: Path,
    overrides: dict,
    out_dir: Path,
    seed: int = 12345,
) -> tuple[Trace, Path | None]:
    params = resolve(workflow, overrides)  # 参数不合规在这里就抛，不进 GPU
    trace = Trace(
        job_id=time.strftime("%Y%m%d-%H%M%S"),
        workflow=workflow.ref,
        params=params,
        seed=seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        graph = json.loads(workflow.graph.read_text(encoding="utf-8"))

        t = time.perf_counter()
        image_name = client.upload_image(Path(image))
        trace.stage("upload", (time.perf_counter() - t) * 1000, file=Path(image).name)

        ckpt = client.resolve_checkpoint(workflow.requires["models"][0])
        out_node = patch_graph(
            graph,
            image_name=image_name,
            ckpt=ckpt,
            positive=POSITIVE.format(style=params["style"]),
            negative=NEGATIVE,
            seed=seed,
            steps=params["steps"],
            cfg=params["cfg"],
            denoise=params["denoise"],
        )

        t = time.perf_counter()
        dest = out_dir / f"{trace.job_id}.png"
        client.run(graph, output_node=out_node, dest=dest)
        trace.stage("generate", (time.perf_counter() - t) * 1000, model=ckpt)

        trace.outcome = "ok"
        return trace, dest

    except Exception as exc:  # 失败也要留证据，别吞异常
        trace.outcome = "failed"
        trace.error_class = _classify(exc)
        trace.error = f"{type(exc).__name__}: {exc}"
        return trace, None
