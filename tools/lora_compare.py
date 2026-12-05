"""LoRA 消融对比：同一 prompt、同一 seed，比较无 LoRA / 250 / 500 / 1000 步。

这是"参数实验"的证据：不靠感觉，靠并排对比。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumen.engine.comfy_client import ComfyClient  # noqa: E402

CKPT = "sd15/v1-5-pruned-emaonly.safetensors"
PROMPT = (
    "lumensty, fashion editorial photo of a woman, standing on a city street, "
    "full body, natural light, sharp focus"
)
NEGATIVE = "blurry, deformed, extra limbs, text, watermark, low quality"
SEED = 12345
STEPS = 10
SIZE = (512, 512)
LORAS = [
    ("none", None),
    ("250", "fashion_style_v1-step00000250.safetensors"),
    ("500", "fashion_style_v1-step00000500.safetensors"),
    ("1000", "fashion_style_v1-step00001000.safetensors"),
]


def build_graph(lora: str | None, ckpt: str) -> dict:
    g: dict = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": ckpt},
            "_meta": {"title": "Checkpoint加载器（简易）"},
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": SIZE[0], "height": SIZE[1], "batch_size": 1},
        },
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "seed": SEED, "steps": STEPS, "cfg": 6.5,
                "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0,
                "latent_image": ["5", 0],
            },
        },
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "lumen/lora_cmp"}},
    }

    if lora:
        g["2"] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["1", 0], "clip": ["1", 1], "lora_name": lora,
                "strength_model": 0.8, "strength_clip": 0.0,
            },
            "_meta": {"title": "LoRA加载器"},
        }
        model_ref, clip_ref = ["2", 0], ["2", 1]
    else:
        model_ref, clip_ref = ["1", 0], ["1", 1]

    g["3"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": PROMPT, "clip": clip_ref},
        "_meta": {"title": "positive"},
    }
    g["4"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": NEGATIVE, "clip": clip_ref},
        "_meta": {"title": "negative"},
    }
    g["6"]["inputs"]["model"] = model_ref
    g["6"]["inputs"]["positive"] = ["3", 0]
    g["6"]["inputs"]["negative"] = ["4", 0]
    return g


def main() -> int:
    out_dir = ROOT / "out" / "_style" / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = ComfyClient(base_url="http://127.0.0.1:8188", job_timeout_s=1800)
    if not client.available():
        print("ComfyUI 不可用")
        return 2

    results = []
    ckpt = client.resolve_checkpoint(CKPT)   # Windows 下要反斜杠，交给客户端解析
    print(f"checkpoint: {ckpt}")
    for name, lora in LORAS:
        dest = out_dir / f"{name}.png"
        t = time.perf_counter()
        try:
            client.run(build_graph(lora, ckpt), output_node="8", dest=dest)
            dt = time.perf_counter() - t
            print(f"[{name:5}] {dt:6.1f}s -> {dest.name}  {dest.stat().st_size:,} bytes")
            results.append((name, dest))
        except Exception as exc:
            print(f"[{name:5}] 失败: {exc}")

    if not results:
        return 1

    from PIL import Image, ImageDraw

    tile = 512
    sheet = Image.new("RGB", (tile * 2, tile * 2 + 56), (14, 16, 20))
    draw = ImageDraw.Draw(sheet)
    for idx, (name, path) in enumerate(results[:4]):
        with Image.open(path) as im:
            im = im.convert("RGB").resize((tile, tile), Image.LANCZOS)
        x, y = (idx % 2) * tile, (idx // 2) * tile
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + tile - 1, y + tile - 1], outline=(30, 34, 42))
        draw.text((x + 12, y + 12), f"LoRA {name}", fill=(255, 255, 255))
    draw.text((12, tile * 2 + 18), f"prompt fixed | seed {SEED} | {STEPS} steps | {SIZE[0]}x{SIZE[1]}", fill=(150, 160, 175))
    dest = ROOT / "out" / "_style" / "lora_ablation.jpg"
    sheet.save(dest, quality=92)
    print(f"\n对比图: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
