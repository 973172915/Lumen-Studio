"""证件照几何：规格加载、构图裁剪、规格化输出、相纸排版。

只做"几何与像素"，不做生成——生成的活交给 ComfyUI 工作流。
这样这一层可以被单测覆盖（不依赖模型、不依赖 GPU）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml
from PIL import Image


@dataclass(frozen=True)
class SizeSpec:
    key: str
    label: str
    w: int
    h: int
    dpi: int


@dataclass(frozen=True)
class Composition:
    face_ratio: float
    head_margin: float
    shoulder_ratio: float


@dataclass
class IdPhotoSpec:
    sizes: dict[str, SizeSpec]
    backgrounds: dict[str, tuple[int, int, int]]
    composition: Composition
    checks: dict
    sheet: dict

    def size(self, key: str) -> SizeSpec:
        if key not in self.sizes:
            raise KeyError(f"未知尺寸 {key!r}；可用：{sorted(self.sizes)}")
        return self.sizes[key]

    def background(self, key: str) -> tuple[int, int, int]:
        if key not in self.backgrounds:
            raise KeyError(f"未知底色 {key!r}；可用：{sorted(self.backgrounds)}")
        return self.backgrounds[key]


def load_spec(path: str | Path) -> IdPhotoSpec:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    sizes = {
        k: SizeSpec(key=k, label=v.get("label", k), w=int(v["w"]), h=int(v["h"]), dpi=int(v.get("dpi", 300)))
        for k, v in (raw.get("sizes") or {}).items()
    }
    backgrounds = {k: tuple(int(c) for c in v) for k, v in (raw.get("backgrounds") or {}).items()}
    comp = raw.get("composition") or {}
    return IdPhotoSpec(
        sizes=sizes,
        backgrounds=backgrounds,
        composition=Composition(
            face_ratio=float(comp.get("face_ratio", 0.5)),
            head_margin=float(comp.get("head_margin", 0.11)),
            shoulder_ratio=float(comp.get("shoulder_ratio", 0.3)),
        ),
        checks=raw.get("checks") or {},
        sheet=raw.get("sheet") or {},
    )


# ---------------------------------------------------------------- 构图裁剪


@dataclass
class CropPlan:
    box: tuple[int, int, int, int]   # 源图上的裁剪框
    target: tuple[int, int]          # 输出尺寸
    face_out: tuple[int, int, int, int]  # 人脸在输出图上的框（用于校验）
    clamped: bool                    # 是否被图片边界夹住


def plan_crop(
    source_size: tuple[int, int],
    face_bbox: tuple[int, int, int, int],
    target: tuple[int, int],
    *,
    face_ratio: float,
    head_margin: float,
) -> CropPlan:
    """按"脸占画面多少、头顶留多少"反推裁剪框。

    source_size: 源图 (w, h)
    face_bbox  : 源图坐标系下的人脸框 (x1, y1, x2, y2)
    target     : 输出像素 (w, h)
    """
    sw, sh = source_size
    tw, th = target
    x1, y1, x2, y2 = face_bbox
    face_h = max(1, y2 - y1)
    face_cx = (x1 + x2) / 2

    # 让脸在输出里占 face_ratio 的高度 → 反推裁剪高度
    crop_h = face_h / max(1e-6, face_ratio)
    crop_w = crop_h * (tw / th)

    top = y1 - head_margin * crop_h
    left = face_cx - crop_w / 2

    # 不夹边界：允许超出原图，缺的部分由 render 用底色补（真实产品就是这么做的，
    # 否则近景特写的肩膀会顶到边框，证件照边框必须干净）
    clamped = left < 0 or top < 0 or left + crop_w > sw or top + crop_h > sh

    # 人脸在输出图上的位置（按同一缩放比例映射）
    scale = th / crop_h if crop_h else 1.0
    face_out = (
        int((x1 - left) * scale),
        int((y1 - top) * scale),
        int((x2 - left) * scale),
        int((y2 - top) * scale),
    )

    return CropPlan(
        box=(int(round(left)), int(round(top)), int(round(left + crop_w)), int(round(top + crop_h))),
        target=(tw, th),
        face_out=face_out,
        clamped=clamped,
    )


def render_idphoto(
    image: Image.Image,
    plan: CropPlan,
    background: tuple[int, int, int],
    *,
    dpi: int = 300,
) -> Image.Image:
    """裁剪 + 缩放 + 贴到纯色底上。

    裁剪框允许超出原图：超出的部分自动露出底色（背景填充），
    这样近景特写也能得到"四周留白"的合规证件照。
    """
    tw, th = plan.target
    sw, sh = image.size
    left, top, right, bottom = plan.box
    box_w = max(1, right - left)
    scale = tw / box_w

    # 与原图的交集
    ix1, iy1 = max(0, left), max(0, top)
    ix2, iy2 = min(sw, right), min(sh, bottom)
    if ix2 <= ix1 or iy2 <= iy1:
        raise ValueError(f"裁剪框与原图没有交集：{plan.box} vs {image.size}")

    piece = image.crop((ix1, iy1, ix2, iy2))
    if piece.mode not in ("RGBA", "LA"):
        piece = piece.convert("RGBA")

    pw = max(1, int(round((ix2 - ix1) * scale)))
    ph = max(1, int(round((iy2 - iy1) * scale)))
    piece = piece.resize((pw, ph), Image.LANCZOS)

    canvas = Image.new("RGB", (tw, th), background)
    paste_x = int(round((ix1 - left) * scale))
    paste_y = int(round((iy1 - top) * scale))
    canvas.paste(piece, (paste_x, paste_y), piece)
    canvas.info["dpi"] = (dpi, dpi)
    return canvas


def save_jpeg(image: Image.Image, dest: str | Path, dpi: int = 300, quality: int = 95) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    image.save(dest, format="JPEG", dpi=(dpi, dpi), quality=quality, subsampling=0)
    return dest


# ---------------------------------------------------------------- 相纸排版


def build_sheet(
    photos: Iterable[Image.Image],
    *,
    paper_mm: tuple[int, int] = (152, 102),
    dpi: int = 300,
    gap_px: int = 20,
    margin_px: int = 30,
    per_row: int | None = None,
) -> Image.Image:
    """把多张证件照排到一张相纸上（6 寸相纸默认一行 4 张）。"""
    items = list(photos)
    if not items:
        raise ValueError("没有可排版的照片")

    mm_per_inch = 25.4
    paper_w = int(paper_mm[0] / mm_per_inch * dpi)
    paper_h = int(paper_mm[1] / mm_per_inch * dpi)
    sheet = Image.new("RGB", (paper_w, paper_h), (255, 255, 255))

    pw, ph = items[0].size
    cols = per_row or max(1, (paper_w - 2 * margin_px + gap_px) // (pw + gap_px))
    rows = max(1, (paper_h - 2 * margin_px + gap_px) // (ph + gap_px))

    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx >= len(items):
                break
            x = margin_px + c * (pw + gap_px)
            y = margin_px + r * (ph + gap_px)
            if x + pw > paper_w or y + ph > paper_h:
                continue
            sheet.paste(items[idx], (x, y))
            idx += 1
        if idx >= len(items):
            break

    sheet.info["dpi"] = (dpi, dpi)
    return sheet


def image_size(path: str | Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def face_bbox_heuristic(image: Image.Image) -> tuple[int, int, int, int]:
    """没有检测模型时的兜底人脸框：肤色掩码 + 中心先验。

    精度一般（实测会低估头顶），只作为最后兜底；优先用 detect_head_bbox。
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = 0.492 * (b - y) + 128
    v = 0.877 * (r - y) + 128
    mask = (y > 60) & (u > 88) & (u < 135) & (v > 130) & (v < 180)
    if mask.mean() < 0.01:
        return (int(w * 0.3), int(h * 0.12), int(w * 0.7), int(h * 0.55))

    ys, xs = np.nonzero(mask)
    cx, cy = w / 2, h * 0.42
    dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    keep = dist < np.percentile(dist, 80)
    xs, ys = xs[keep], ys[keep]
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    fh = max(1, y2 - y1)
    y2 = y1 + int(fh * 0.72)
    if (x2 - x1) > (y2 - y1) * 1.1:
        mid = (x1 + x2) // 2
        half = int((y2 - y1) * 0.42)
        x1, x2 = mid - half, mid + half
    return (max(0, x1), max(0, y1), min(w, x2), min(h, y2))


def face_bbox_cv2(image: Image.Image) -> tuple[int, int, int, int] | None:
    """OpenCV Haar 正面人脸检测。证件照是正脸，这个够用且零模型下载。"""
    try:
        import cv2
    except ImportError:
        return None

    arr = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        return None
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=5,
        minSize=(max(24, w // 12), max(24, h // 12)),
    )
    if len(faces) == 0:
        return None
    x, y, bw, bh = max(faces, key=lambda f: int(f[2]) * int(f[3]))
    return (int(x), int(y), int(x + bw), int(y + bh))


def detect_head_bbox(image: Image.Image) -> tuple[tuple[int, int, int, int], str]:
    """返回"头部框"（含头发），并说明用的哪种检测。

    Haar 的人脸框约等于"眉毛到下巴"，而证件照规范讲的是"头顶到下巴"，
    所以向上扩 35%、向下扩 5%、左右各扩 8%。
    """
    h, w = image.size[1], image.size[0]
    face = face_bbox_cv2(image)
    if face is not None:
        x1, y1, x2, y2 = face
        fw, fh = x2 - x1, y2 - y1
        head = (
            max(0, int(x1 - fw * 0.08)),
            max(0, int(y1 - fh * 0.35)),
            min(w, int(x2 + fw * 0.08)),
            min(h, int(y2 + fh * 0.05)),
        )
        return head, "opencv-haar"

    return face_bbox_heuristic(image), "heuristic"
