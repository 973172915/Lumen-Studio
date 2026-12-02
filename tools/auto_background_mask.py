"""自动生成"背景遮罩"：白色 = 背景（要换掉），黑色 = 主体（保留）。

原理很简单但很实用：**棚拍/证件照的背景是纯色**，所以
1. 采样四角颜色作为背景色；
2. 算每个像素与该颜色的距离，近距离判为背景；
3. 形态学清理 + 边缘羽化，避免锯齿。

适用：纯色/渐变背景的人像（棚拍、证件照、白墙）。
不适用：复杂背景（街景、室内杂物）——那种要用分割模型（rembg / SAM）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def auto_background_mask(
    src: Path,
    dst: Path,
    *,
    tolerance: float = 42.0,
    feather: int = 5,
    expand: int = 3,
    protect: float = 0.0,
) -> Path:
    im = Image.open(src).convert("RGB")
    data = np.asarray(im, dtype=np.float32)
    h, w, _ = data.shape

    # 1) 四角采样背景色（取 5x5 小片的中位数，抗噪）
    k = 5
    corners = [
        data[:k, :k], data[:k, w - k:], data[h - k:, :k], data[h - k:, w - k:],
    ]
    samples = np.concatenate([c.reshape(-1, 3) for c in corners], axis=0)
    bg_color = np.median(samples, axis=0)
    print(f"背景色估计: RGB({bg_color[0]:.0f}, {bg_color[1]:.0f}, {bg_color[2]:.0f})")

    # 2) 颜色距离 -> 背景概率
    dist = np.linalg.norm(data - bg_color.reshape(1, 1, 3), axis=2)
    mask = (dist < tolerance).astype(np.uint8) * 255

    # 2.5) 中心保护：人像主体在画面中部，用椭圆强制保留（避免深色头发被当背景）
    if protect > 0:
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w / 2, h * 0.44
        rx, ry = w * protect, h * (protect + 0.08)
        inside = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        mask[inside] = 0
        print(f"中心保护: 椭圆半径 {rx:.0f}x{ry:.0f}，覆盖 {(inside.mean()*100):.1f}% 画面")

    # 3) 形态学：闭运算填小洞（用 PIL 的 MaxFilter/MinFilter 近似）
    m = Image.fromarray(mask, mode="L")
    if expand > 0:
        m = m.filter(ImageFilter.MaxFilter(2 * expand + 1))   # 膨胀：把背景往主体边缘推一点
        m = m.filter(ImageFilter.MinFilter(2 * expand + 1))   # 腐蚀回来：去毛刺
    if feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(radius=feather))

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    m.save(dst)

    covered = float((np.asarray(m) > 127).mean())
    print(f"遮罩已生成: {dst} ({w}x{h})，背景占比 {covered*100:.1f}%")
    if covered < 0.05:
        print("警告：背景占比过小，可能是背景色与主体太接近，调大 --tolerance")
    if covered > 0.95:
        print("警告：几乎整张图都被判为背景，调小 --tolerance")
    return dst


def main() -> int:
    p = argparse.ArgumentParser(description="按背景色自动生成背景遮罩")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--tolerance", type=float, default=42.0, help="颜色距离阈值，越大抠得越狠")
    p.add_argument("--feather", type=int, default=5, help="边缘羽化半径")
    p.add_argument("--expand", type=int, default=3, help="形态学膨胀/腐蚀半径")
    p.add_argument("--protect", type=float, default=0.0,
                   help="中心保护椭圆半径占宽度比例，如 0.34（人像建议 0.3~0.4）")
    args = p.parse_args()
    auto_background_mask(
        Path(args.src), Path(args.dst),
        tolerance=args.tolerance, feather=args.feather, expand=args.expand,
        protect=args.protect,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
