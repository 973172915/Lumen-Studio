"""给成品证件照生成"补身"遮罩（在 ComfyUI 里手跑换西装时用）。

用法：
    python tools/make_body_mask.py out/_out/idphoto_one_inch_blue.jpg
    -> 生成同目录 idphoto_one_inch_blue_bodymask.png

然后在 ComfyUI 里：
    加载图像        = 那张证件照 jpg
    加载图像（作为遮罩）= 生成的 _bodymask.png（通道 red）
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from lumen.spec.clothes import body_fill_mask  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    src = Path(sys.argv[1])
    if not src.exists():
        print(f"文件不存在：{src}")
        return 2
    top_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.58

    with Image.open(src) as im:
        mask = body_fill_mask(im.convert("RGB"), top_ratio=top_ratio)
        dest = src.with_name(f"{src.stem}_bodymask.png")
        mask.save(dest)
        print(f"遮罩已生成: {dest}  ({mask.size[0]}x{mask.size[1]}, 从 {top_ratio:.0%} 高度开始)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
