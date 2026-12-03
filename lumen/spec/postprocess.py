"""证件照后处理：把 ComfyUI 出的"抠图+底色"图，规格化成证件照并做合规校验。

分工：
- ComfyUI 负责像素（抠图 + 纯色底）
- 这里负责规格（裁剪、DPI、排版）与规则（6 条合规校验）
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from ..compliance import evaluate
from .geometry import (
    build_sheet,
    detect_head_bbox,
    load_spec,
    plan_crop,
    render_idphoto,
    save_jpeg,
)


def run_idphoto(
    image_path: str | Path,
    *,
    config: str | Path,
    size: str = "one_inch",
    bg: str = "blue",
    make_sheet: bool = True,
    sheet_count: int = 6,
) -> dict:
    """返回产物字典：证件照 jpg、相纸 jpg、合规报告。"""
    image_path = Path(image_path)
    spec = load_spec(config)
    size_spec = spec.size(size)
    bg_rgb = spec.background(bg)

    with Image.open(image_path) as im:
        img = im.convert("RGB")
        head, detector = detect_head_bbox(img)
        plan = plan_crop(
            img.size,
            head,
            (size_spec.w, size_spec.h),
            face_ratio=spec.composition.face_ratio,
            head_margin=spec.composition.head_margin,
        )
        photo = render_idphoto(img.convert("RGBA"), plan, bg_rgb, dpi=size_spec.dpi)
        jpg = save_jpeg(
            photo,
            image_path.with_name(f"idphoto_{size}_{bg}.jpg"),
            dpi=size_spec.dpi,
        )
        report = evaluate(jpg, plan.face_out, spec.checks, bg_color=bg_rgb)

        result = {
            "idphoto": str(jpg),
            "size": size,
            "bg": bg,
            "detector": detector,
            "head_bbox": list(head),
            "crop_box": list(plan.box),
            "face_out": list(plan.face_out),
            "compliance": report.as_dict(),
        }

        dpi = int(spec.sheet.get("dpi", 300))
        if make_sheet:
            photos = [render_idphoto(img.convert("RGBA"), plan, bg_rgb, dpi=size_spec.dpi)
                      for _ in range(sheet_count)]
            sheet = build_sheet(
                photos,
                paper_mm=tuple(spec.sheet.get("paper_mm", [152, 102])),
                dpi=dpi,
                gap_px=int(spec.sheet.get("gap_px", 20)),
                margin_px=int(spec.sheet.get("margin_px", 30)),
            )
            sheet_path = save_jpeg(sheet, image_path.with_name(f"sheet_{size}_{bg}.jpg"), dpi=dpi)
            result["sheet"] = str(sheet_path)

    return result
