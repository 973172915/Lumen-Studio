"""验证 LumenMatte 节点在 ComfyUI 里真的能跑。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(r"F:\portfolio\lumen")
sys.path.insert(0, str(ROOT))

from lumen.engine.comfy_client import ComfyClient  # noqa: E402  (项目自己的客户端)


def main() -> int:
    client = ComfyClient(base_url="http://127.0.0.1:8188", job_timeout_s=300)
    if not client.available():
        print("ComfyUI 不可用")
        return 2

    src = Path(r"F:\portfolio\lumen\out\_in\portrait_536.png")
    name = client.upload_image(src, filename="matte_test_src.png")

    graph = {
        "1": {"class_type": "LoadImage", "inputs": {"image": name}, "_meta": {"title": "source"}},
        "2": {
            "class_type": "LumenMatte",
            "inputs": {
                "image": ["1", 0],
                "model": "isnet-general-use",
                "alpha_matting": "disable",
                "mask_mode": "background",
            },
        },
        "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "lumen/matte"}},
    }

    t = time.perf_counter()
    dest = ROOT / "out" / "_out" / "matte_test.png"
    client.run(graph, output_node="3", dest=dest)
    print(f"节点执行成功：{dest}  ({dest.stat().st_size:,} bytes, {time.perf_counter()-t:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
