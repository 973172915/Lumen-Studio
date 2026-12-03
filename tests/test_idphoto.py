"""证件照规格与合规校验的测试（纯几何 + 像素，不依赖模型/GPU）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from lumen.compliance import evaluate as compliance_evaluate
from lumen.spec import (
    build_sheet,
    face_bbox_heuristic,
    load_spec,
    plan_crop,
    render_idphoto,
    save_jpeg,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC = load_spec(ROOT / "configs" / "idphoto.yaml")


# ---------------------------------------------------------------- 规格


def test_spec_loads_sizes_and_backgrounds():
    assert SPEC.size("one_inch").w == 295
    assert SPEC.size("two_inch").h == 579
    assert SPEC.background("white") == (255, 255, 255)
    assert SPEC.background("blue") == (67, 142, 219)
    with pytest.raises(KeyError):
        SPEC.size("nope")


# ---------------------------------------------------------------- 构图


def test_plan_crop_hits_face_ratio_and_head_margin():
    source = (1000, 1500)
    face = (350, 300, 650, 700)          # 400 高
    target = (295, 413)
    plan = plan_crop(source, face, target, face_ratio=0.5, head_margin=0.11)

    out_h = plan.face_out[3] - plan.face_out[1]
    assert out_h / target[1] == pytest.approx(0.5, abs=0.02)
    assert plan.face_out[1] / target[1] == pytest.approx(0.11, abs=0.02)
    assert plan.box[2] - plan.box[0] > 0 and plan.box[3] - plan.box[1] > 0


def test_plan_crop_marks_out_of_bounds_instead_of_shrinking():
    """近景特写必然要出界；出界不是错，靠底色补。"""
    source = (400, 400)
    face = (10, 5, 110, 105)            # 贴左上角
    plan = plan_crop(source, face, (295, 413), face_ratio=0.5, head_margin=0.11)
    assert plan.clamped
    assert plan.box[0] < 0 or plan.box[1] < 0 or plan.box[2] > source[0] or plan.box[3] > source[1]


def test_render_fills_background_for_out_of_bounds_crop():
    src = _rgba_portrait((300, 400))
    plan = plan_crop(src.size, (10, 5, 110, 105), (295, 413), face_ratio=0.5, head_margin=0.11)
    assert plan.clamped
    out = render_idphoto(src, plan, (67, 142, 219), dpi=300)
    arr = np.asarray(out)
    assert out.size == (295, 413)
    # 左上角应该在原图之外 → 纯底色
    assert tuple(arr[0, 0]) == (67, 142, 219)


# ---------------------------------------------------------------- 渲染


def _rgba_portrait(size=(600, 800)) -> Image.Image:
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    w, h = size
    d.ellipse([w * 0.3, h * 0.15, w * 0.7, h * 0.55], fill=(225, 180, 150, 255))   # 脸
    d.rectangle([w * 0.25, h * 0.5, w * 0.75, h], fill=(60, 60, 80, 255))         # 身体
    return img


def test_render_composites_background_and_size(tmp_path: Path):
    src = _rgba_portrait()
    face = (180, 120, 420, 440)
    plan = plan_crop(src.size, face, (295, 413), face_ratio=0.5, head_margin=0.11)
    out = render_idphoto(src, plan, (255, 255, 255), dpi=300)

    assert out.size == (295, 413)
    assert out.mode == "RGB"
    # 角上应该是纯白背景
    arr = np.asarray(out)
    assert arr[2, 2].mean() > 250


def test_save_jpeg_sets_dpi(tmp_path: Path):
    src = _rgba_portrait()
    plan = plan_crop(src.size, (180, 120, 420, 440), (295, 413), face_ratio=0.5, head_margin=0.11)
    out = render_idphoto(src, plan, (255, 255, 255))
    dest = save_jpeg(out, tmp_path / "id.jpg", dpi=300)
    with Image.open(dest) as im:
        assert im.size == (295, 413)
        assert round(im.info.get("dpi", (0, 0))[0]) == 300


# ---------------------------------------------------------------- 排版


def test_build_sheet_fits_on_six_inch_paper():
    photos = [Image.new("RGB", (295, 413), (255, 255, 255)) for _ in range(8)]
    sheet = build_sheet(photos, paper_mm=(152, 102), dpi=300)
    assert sheet.size == (int(152 / 25.4 * 300), int(102 / 25.4 * 300))
    with pytest.raises(ValueError):
        build_sheet([])


# ---------------------------------------------------------------- 合规校验


def _ideal_idphoto(path: Path, *, blur: float = 0.0, noisy_bg: bool = False) -> Path:
    """造一张"合规"的证件照：纯白底 + 居中脸 + 纹理（保证清晰度）。"""
    w, h = 295, 413
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    y1, y2 = int(h * 0.11), int(h * 0.11 + h * 0.5)
    x1, x2 = int(w * 0.30), int(w * 0.70)
    d.ellipse([x1, y1, x2, y2], fill=(200, 155, 130))
    for i in range(y1, y2, 7):                       # 纹理：保证拉普拉斯方差够
        d.line([(x1, i), (x2, i)], fill=(190, 145, 120))
    if noisy_bg:
        arr = np.asarray(img).astype(np.int16)
        rng = np.random.default_rng(0)
        arr[:, :40] = np.clip(arr[:, :40] + rng.normal(0, 12, (h, 40, 3)), 0, 255)
        img = Image.fromarray(arr.astype(np.uint8))
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))
    img.save(path)
    return path


def test_compliance_passes_on_ideal_idphoto(tmp_path: Path):
    p = _ideal_idphoto(tmp_path / "ideal.png")
    face = (int(295 * 0.30), int(413 * 0.11), int(295 * 0.70), int(413 * 0.61))
    report = compliance_evaluate(p, face, SPEC.checks)
    assert report.passed, [f.as_dict() for f in report.findings]
    assert report.score == 100.0


def test_compliance_flags_blur(tmp_path: Path):
    p = _ideal_idphoto(tmp_path / "blur.png", blur=6)
    face = (int(295 * 0.30), int(413 * 0.11), int(295 * 0.70), int(413 * 0.61))
    report = compliance_evaluate(p, face, SPEC.checks)
    assert not report.passed
    assert any(f.id == "ID-04" and not f.passed for f in report.findings)


def test_compliance_flags_dirty_background(tmp_path: Path):
    p = _ideal_idphoto(tmp_path / "dirty.png", noisy_bg=True)
    face = (int(295 * 0.30), int(413 * 0.11), int(295 * 0.70), int(413 * 0.61))
    report = compliance_evaluate(p, face, SPEC.checks)
    assert not report.passed
    assert any(f.id in ("ID-01", "ID-05") and not f.passed for f in report.findings)


def test_compliance_flags_bad_face_ratio(tmp_path: Path):
    p = _ideal_idphoto(tmp_path / "bigface.png")
    face = (40, 10, 250, 400)     # 脸几乎占满 → 比例越界
    report = compliance_evaluate(p, face, SPEC.checks)
    assert not report.passed
    assert any(f.id == "ID-02" and not f.passed for f in report.findings)


def test_compliance_without_face_bbox_marks_fail(tmp_path: Path):
    p = _ideal_idphoto(tmp_path / "x.png")
    report = compliance_evaluate(p, None, SPEC.checks)
    assert not report.passed
    assert any(f.id == "ID-02" for f in report.findings)


# ---------------------------------------------------------------- 兜底检测


def test_face_bbox_heuristic_returns_plausible_box():
    img = _rgba_portrait().convert("RGB")
    x1, y1, x2, y2 = face_bbox_heuristic(img)
    assert 0 <= x1 < x2 <= img.width
    assert 0 <= y1 < y2 <= img.height
    assert (y2 - y1) > 20
