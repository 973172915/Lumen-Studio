"""验证 Lumen 证件照出片节点：抠图(蓝底) -> 证件照出片(一寸) -> 保存。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumen.engine.comfy_client import ComfyClient  # noqa: E402


def main() -> int:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "out/_in/portrait_536.png")
    if not src.exists():
        print(f"源图不存在：{src}")
        return 2

    graph = json.loads((ROOT / "graphs" / "idphoto_node.v0.1.0.json").read_text(encoding="utf-8"))
    client = ComfyClient(base_url="http://127.0.0.1:8188", job_timeout_s=300)
    if not client.available():
        print("ComfyUI 不可用")
        return 2

    name = client.upload_image(src, filename=f"nodetest_{int(time.time())}_{src.name}")
    graph["1"]["inputs"]["image"] = name

    dest = ROOT / "out" / "_id" / "node_idphoto.png"
    t = time.perf_counter()
    client.run(graph, output_node="4", dest=dest)
    print(f"出图: {dest}  {dest.stat().st_size:,} bytes  {time.perf_counter()-t:.1f}s")

    from PIL import Image

    with Image.open(dest) as im:
        print(f"尺寸: {im.size}  模式: {im.mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
