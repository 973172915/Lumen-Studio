"""测试 rembg 抠图：效果 + 速度（用 ComfyUI 自带 venv 跑）。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from rembg import new_session, remove

src = Path(sys.argv[1] if len(sys.argv) > 1 else r"F:\portfolio\lumen\out\_in\portrait_536.png")
out_dir = Path(r"F:\portfolio\lumen\out\_in")

t0 = time.perf_counter()
session = new_session("isnet-general-use")
print(f"模型加载: {time.perf_counter() - t0:.2f}s")

im = Image.open(src).convert("RGB")
t1 = time.perf_counter()
cut = remove(im, session=session)
print(f"抠图耗时: {time.perf_counter() - t1:.2f}s  ({im.size[0]}x{im.size[1]})")

alpha = np.asarray(cut.getchannel("A"), dtype=np.uint8)
print(f"前景占比: {(alpha > 127).mean() * 100:.1f}%")

cut.save(out_dir / "rembg_fg.png")
Image.fromarray(255 - alpha).save(out_dir / "rembg_bg_mask.png")
print("已保存: rembg_fg.png / rembg_bg_mask.png")
