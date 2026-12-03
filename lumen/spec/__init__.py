"""证件照规格：几何、裁剪、排版。"""

from __future__ import annotations

from .geometry import (
    Composition,
    CropPlan,
    IdPhotoSpec,
    SizeSpec,
    build_sheet,
    detect_head_bbox,
    face_bbox_cv2,
    face_bbox_heuristic,
    image_size,
    load_spec,
    plan_crop,
    render_idphoto,
    save_jpeg,
)

__all__ = [
    "IdPhotoSpec",
    "SizeSpec",
    "Composition",
    "CropPlan",
    "load_spec",
    "plan_crop",
    "render_idphoto",
    "save_jpeg",
    "build_sheet",
    "image_size",
    "face_bbox_heuristic",
    "face_bbox_cv2",
    "detect_head_bbox",
]
