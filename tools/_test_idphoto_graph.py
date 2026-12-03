"""验证证件照的 ComfyUI 图：加载图像 -> LumenMatte(底色) -> 保存图像。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumen.engine.comfy_client import ComfyClient  # noqa: E402


def main() -> int:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "out/_in/portrait_536.png")
    if not src.exists():
        print(f"源图不存在：{src}")
        return 2
    # 用**原图**（不是抠好的图），验证 ComfyUI 里"抠图 + 底色"是一步完成的

    graph = json.loads((ROOT / "graphs" / "idphoto.v0.1.0.json").read_text(encoding="utf-8"))
    client = ComfyClient(base_url="http://127.0.0.1:8188", job_timeout_s=300)
    if not client.available():
        print("ComfyUI 不可用")
        return 2

    name = client.upload_image(src, filename=f"idphoto_test_{src.name}")
    graph["1"]["inputs"]["image"] = name

    for bg in ("white", "blue", "red"):
        graph["2"]["inputs"]["bg_color"] = bg
        dest = ROOT / "out" / "_id" / f"comfy_{bg}.png"
        client.run(graph, output_node="3", dest=dest)
        print(f"{bg}: {dest.name}  {dest.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
