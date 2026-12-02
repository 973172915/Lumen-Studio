"""生成遮罩图：白色=要重绘的区域，黑色=保留。

用法：
    python tools/make_mask.py 源图.png 遮罩.png --bottom 0.15
    python tools/make_mask.py 源图.png 遮罩.png --rect 0,520,384,576

为什么要单独一张遮罩图：
- 遮罩编辑器画的 mask 存在 ComfyUI 的 clipspace 里，和那次上传绑定，脚本调不了；
- 遮罩图是普通文件，可以当参数传给引擎（后续 --mask 就是这么实现）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--bottom", type=float, default=None, help="底部多大比例要重绘，如 0.15")
    p.add_argument("--top", type=float, default=None, help="顶部多大比例要重绘，如 0.1")
    p.add_argument("--rect", default=None, help="像素矩形 x1,y1,x2,y2")
    args = p.parse_args()

    src = Path(args.src)
    with Image.open(src) as im:
        w, h = im.size

    mask = Image.new("L", (w, h), 0)          # 全黑 = 全部保留
    draw = ImageDraw.Draw(mask)

    if args.rect:
        x1, y1, x2, y2 = (int(v) for v in args.rect.split(","))
        draw.rectangle([x1, y1, x2, y2], fill=255)
    else:
        if args.top:
            draw.rectangle([0, 0, w, int(h * args.top)], fill=255)
        if args.bottom:
            draw.rectangle([0, int(h * (1 - args.bottom)), w, h], fill=255)

    if mask.getbbox() is None:
        print("警告：遮罩全黑，没有任何区域会被重绘；加上 --bottom 或 --rect")
        return 1

    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    mask.save(dst)
    print(f"已生成 {dst}  ({w}x{h})，白色区域 = 要重绘")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
