"""manifest 加载：把 YAML 变成结构化对象。"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ParamSpec:
    name: str
    type: str = "float"
    default: Any = None
    min: float | None = None
    max: float | None = None
    values: list | None = None
    hint: str = ""


@dataclass
class Workflow:
    id: str
    version: str
    display: str
    graph: Path
    description: str = ""
    params: dict[str, ParamSpec] = field(default_factory=dict)
    requires: dict = field(default_factory=dict)
    estimate: dict = field(default_factory=dict)
    output: dict = field(default_factory=dict)
    postprocess: dict = field(default_factory=dict)
    preprocess: dict = field(default_factory=dict)
    preflight: dict = field(default_factory=dict)
    presets: str = ""
    prompt_cfg: dict = field(default_factory=dict)

    @property
    def ref(self) -> str:
        return f"{self.id}@{self.version}"


def _resolve_graph(raw_graph: str, manifest: Path) -> Path:
    """解析 graph 路径。

    规则（按顺序尝试）：
    1. 绝对路径直接用；
    2. 相对当前工作目录（正常在仓库根跑 `python -m lumen` 就是这条）；
    3. 从 manifest 所在目录逐级往上找（最多 4 级），找到就返回。
    """
    p = Path(raw_graph)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    cur = manifest.parent
    for _ in range(4):
        candidate = cur / p
        if candidate.exists():
            return candidate.resolve()
        cur = cur.parent
    return (manifest.parent / p).resolve()  # 找不到就交给调用方报错


def load_workflow(path: Path) -> Workflow:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"manifest 不存在：{path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for key in ("id", "version", "graph"):
        if key not in raw:
            raise ValueError(f"manifest 缺少必填字段 {key!r}：{path}")

    params: dict[str, ParamSpec] = {}
    for name, spec in (raw.get("params") or {}).items():
        params[name] = ParamSpec(
            name=name,
            type=str(spec.get("type", "float")),
            default=spec.get("default"),
            min=spec.get("min"),
            max=spec.get("max"),
            values=spec.get("values"),
            hint=str(spec.get("hint", "")),
        )

    # graph 路径：绝对路径、相对 CWD、或相对 manifest 逐级向上找
    graph = _resolve_graph(str(raw["graph"]), path)

    return Workflow(
        id=str(raw["id"]),
        version=str(raw["version"]),
        display=str(raw.get("display", raw["id"])),
        graph=graph,
        description=str(raw.get("description", "")),
        params=params,
        requires=dict(raw.get("requires") or {}),
        estimate=dict(raw.get("estimate") or {}),
        output=dict(raw.get("output") or {}),
        postprocess=dict(raw.get("postprocess") or {}),
        preprocess=dict(raw.get("preprocess") or {}),
        preflight=dict(raw.get("preflight") or {}),
        presets=str(raw.get("presets", "") or ""),
        prompt_cfg=dict(raw.get("prompt") or {}),
    )