"""参数对比：同一张照片，不同 denoise / LoRA 强度，看"保脸 vs 上风格"的平衡。

用法：
    python tools/param_compare.py out/_in/portrait_536.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumen.engine.comfy_client import ComfyClient  # noqa: E402

VARIANTS = [
    ("d0.35_s0.5", 0.35, 0.5),
    ("d0.45_s0.6", 0.45, 0.6),
    ("d0.55_s0.75", 0.55, 0.75),
]


def build(src_name: str, denoise: float, strength: float, seed: int = 12345, steps: int = 16, ckpt: str = "") -> dict:
    g = json.loads((ROOT / "graphs" / "fashion_portrait.v0.1.0.json").read_text(encoding="utf-8"))
    g["1"]["inputs"]["image"] = src_name
    g["3"]["inputs"]["ckpt_name"] = ckpt
    g["4"]["inputs"]["strength_model"] = strength
    g["8"]["inputs"]["denoise"] = denoise
    g["8"]["inputs"]["seed"] = seed
    g["8"]["inputs"]["steps"] = steps
    return g


def main() -> int:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "out/_in/portrait_536.png")
    if not src.exists():
        print(f"源图不存在：{src}")
        return 2

    out_dir = ROOT / "out" / "_style" / "params"
    out_dir.mkdir(parents=True, exist_ok=True)

    client = ComfyClient(base_url="http://127.0.0.1:8188", job_timeout_s=1800)
    if not client.available():
        print("ComfyUI 不可用")
        return 2

    ckpt = client.resolve_checkpoint("sd15/v1-5-pruned-emaonly.safetensors")
    name = client.upload_image(src, filename=f"pcompare_{int(time.time())}_{src.name}")

    results = []
    for label, denoise, strength in VARIANTS:
        dest = out_dir / f"{label}.png"
        t = time.perf_counter()
        try:
            client.run(build(name, denoise, strength, ckpt=ckpt), output_node="10", dest=dest)
            dt = time.perf_counter() - t
            print(f"[{label:12}] {dt:6.1f}s  {dest.stat().st_size:,} bytes")
            results.append((label, dest))
        except Exception as exc:
            print(f"[{label:12}] 失败: {exc}")

    if not results:
        return 1

    from PIL import Image, ImageDraw

    tile = 512
    cols = len(results) + 1
    sheet = Image.new("RGB", (tile * cols, tile + 52), (14, 16, 20))
    draw = ImageDraw.Draw(sheet)

    with Image.open(src) as im:
        sheet.paste(im.convert("RGB").resize((tile, tile), Image.LANCZOS), (0, 0))
    draw.text((12, 12), "original", fill=(255, 255, 255))

    for idx, (label, path) in enumerate(results, start=1):
        with Image.open(path) as im:
            sheet.paste(im.convert("RGB").resize((tile, tile), Image.LANCZOS), (idx * tile, 0))
        draw.text((idx * tile + 12, 12), label, fill=(255, 255, 255))

    draw.text((12, tile + 18), "same seed / 16 steps / 512x512 / fashion_style_v1-step500", fill=(150, 160, 175))
    dest = ROOT / "out" / "_style" / "param_compare.jpg"
    sheet.save(dest, quality=92)
    print(f"\n对比图: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
