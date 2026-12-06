"""跨解释器调用提示词编译器。

为什么要桥接：LLM 的 torch/transformers 装在 ComfyUI 的 venv 里，
而引擎跑在 lumen 的 venv（没有 torch）。所以引擎侧用子进程调用 ComfyUI 的 python。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


class PromptBridgeError(RuntimeError):
    """子进程改写失败。"""


def compile_prompt(
    user_text: str,
    *,
    python: str,
    model_dir: str,
    max_new_tokens: int = 220,
    timeout_s: float = 300.0,
) -> dict:
    if not python or not str(python).strip():
        raise PromptBridgeError("没有配置 python（manifest 的 prompt.python）")
    if not Path(python).is_file():
        raise PromptBridgeError(f"python 不是可执行文件：{python}")

    cmd = [
        str(python), "-m", "lumen.prompt.compiler", user_text,
        "--model", str(model_dir),
        "--json",
        "--max-new-tokens", str(max_new_tokens),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    proc = subprocess.run(
        cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=timeout_s,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-600:]
        raise PromptBridgeError(f"提示词编译失败：{tail}")

    for line in reversed((proc.stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    raise PromptBridgeError(f"子进程没有返回 JSON：{(proc.stdout or '')[-300:]}")
