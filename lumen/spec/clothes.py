"""换装遮罩：根据人脸框推出"衣服区域"，只重绘这块，头/脸/手不动。

规则（正面证件照）：
- 上边界：下巴往下一点（脸框底部 + 0.18 倍脸高），避免吃到下巴和脖子
- 下边界：画面底部
- 左右：以脸中心为中心，各扩 1.7 倍脸宽（覆盖肩宽），再限制在画面内
- 边缘羽化，避免贴片感

为什么用几何规则而不是分割模型：证件照是标准正面构图，人脸框已经给了可靠的参照系；
分割模型（时装分割）要额外装节点和模型，收益不成正比。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def suit_mask(
    image: Image.Image,
    head_bbox: tuple[int, int, int, int],
    *,
    top_gap: float = 0.18,
    width_ratio: float = 1.7,
    feather: int = 6,
) -> Image.Image:
    """生成"要换成西装"的区域遮罩（L 模式，白=重绘）。"""
    w, h = image.size
    x1, y1, x2, y2 = head_bbox
    face_h = max(1, y2 - y1)
    face_cx = (x1 + x2) / 2
    face_w = max(1, x2 - x1)

    top = int(min(h - 1, y2 + top_gap * face_h))
    half = width_ratio * face_w
    left = int(max(0, face_cx - half))
    right = int(min(w, face_cx + half))

    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    d.rectangle([left, top, right, h], fill=255)

    # 上边缘做一点圆角，避免一条直线切在锁骨上
    radius = max(8, int(face_w * 0.22))
    d.ellipse([left, top - radius, left + 2 * radius, top + radius], fill=255)
    d.ellipse([right - 2 * radius, top - radius, right, top + radius], fill=255)

    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))
    return mask


def save_mask(mask: Image.Image, dest: str | Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    mask.save(dest)
    return dest


def body_fill_mask(
    image: Image.Image,
    *,
    top_ratio: float = 0.58,
    feather: int = 8,
) -> Image.Image:
    """成品画布上的"补身"遮罩：下巴以下整条（用来生成肩膀 + 西装 + 胸前的衣服）。

    用于原图本身没有身体的近景照：裁剪后下半部是空底色，
    需要靠 inpaint 把"肩膀和西装"生成出来，而不是留一块空白。
    """
    w, h = image.size
    top = int(h * top_ratio)
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    d.rectangle([0, top, w, h], fill=255)
    # 上沿做弧形，贴合下巴/肩线，避免一条直线切在脖子上
    radius = int(w * 0.18)
    d.ellipse([-radius, top - radius, radius, top + radius], fill=255)
    d.ellipse([w - radius, top - radius, w + radius, top + radius], fill=255)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))
    return mask


def suit_mask_for_crop(
    source_size: tuple[int, int],
    plan,
    *,
    top_ratio: float = 0.56,
    feather: int = 8,
) -> Image.Image:
    """按"输出构图"算衣服区域，再映射回源图坐标。

    为什么这么做：证件照的构图是固定比例（脸占 50%、头顶留 11%），
    所以"衣服区域"在**输出图**上是一个稳定的横条（下巴以下 → 画面底部）。
    直接在源图上按人脸框推，遇到大头像会算不出来（脸框下沿已经贴底）。

    plan: spec.geometry.CropPlan（提供 box 和 target）
    """
    sw, sh = source_size
    tw, th = plan.target
    left, top, right, bottom = plan.box
    box_w = max(1, right - left)
    scale = tw / box_w  # 输出像素 / 源图像素

    # 输出图上的衣服带：y ∈ [top_ratio*th, th]
    out_y1 = int(top_ratio * th)
    src_y1 = int(top + out_y1 / scale)
    src_y1 = max(0, min(sh - 1, src_y1))

    # 横向铺满裁剪宽度（超出画面部分自然没有像素）
    x1 = max(0, left)
    x2 = min(sw, right)

    mask = Image.new("L", (sw, sh), 0)
    d = ImageDraw.Draw(mask)
    d.rectangle([x1, src_y1, x2, sh], fill=255)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))
    return mask


def preview(image: Image.Image, mask: Image.Image, dest: str | Path) -> Path:
    """红色叠加预览：一眼看出会改哪块。"""
    base = image.convert("RGB")
    red = Image.new("RGB", base.size, (255, 40, 40))
    solid = Image.composite(red, base, mask.point(lambda v: 255 if v > 100 else 0))
    out = Image.blend(base, solid, 0.55)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(dest)
    return dest
