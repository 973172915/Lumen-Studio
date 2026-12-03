"""证件照合规校验：6 条可量化规则。

为什么需要：证件照是要拿去交材料/办证的，**背景不纯、留白不对、脸占比不对会被退回**。
这是"用户体验问题"，而不是"好看不好看"——正是 JD 里"用数据手段解决体验问题"的落点。

每条规则都返回 (是否通过, 实测值, 阈值)，报告可直接给前端展示。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Finding:
    id: str
    name: str
    passed: bool
    value: float | None = None
    threshold: str = ""
    detail: str = ""

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "passed": self.passed,
            "value": None if self.value is None else round(self.value, 3),
            "threshold": self.threshold,
            "detail": self.detail,
        }


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(f.passed for f in self.findings)

    @property
    def score(self) -> float:
        if not self.findings:
            return 100.0
        ok = sum(1 for f in self.findings if f.passed)
        return round(ok / len(self.findings) * 100, 1)

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "score": self.score,
            "findings": [f.as_dict() for f in self.findings],
        }


# ---------------------------------------------------------------- 图像工具


def _rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def corner_patches(rgb: np.ndarray, frac: float = 0.08) -> np.ndarray:
    """取四角小块（证件照的背景都在角上）。"""
    h, w, _ = rgb.shape
    ph = max(2, int(h * frac))
    pw = max(2, int(w * frac))
    return np.concatenate(
        [
            rgb[:ph, :pw].reshape(-1, 3),
            rgb[:ph, -pw:].reshape(-1, 3),
            rgb[-ph:, :pw].reshape(-1, 3),
            rgb[-ph:, -pw:].reshape(-1, 3),
        ]
    )


def sharpness(rgb: np.ndarray) -> float:
    g = _luma(rgb)
    lap = (
        -4.0 * g
        + np.roll(g, 1, axis=0)
        + np.roll(g, -1, axis=0)
        + np.roll(g, 1, axis=1)
        + np.roll(g, -1, axis=1)
    )
    return float(lap.var())


# ---------------------------------------------------------------- 六条规则


def border_pixels(
    rgb: np.ndarray,
    frac: float = 0.06,
    sides: tuple[str, ...] = ("top", "left", "right"),
    height_limit: float = 0.55,
) -> np.ndarray:
    """取图片边框像素。

    证件照默认只取 **上边 + 左右两侧的上半段**（肩线以上）：
    - 底边是人物的肩膀/西装，本来就该占满；
    - 左右下段也是肩膀，触边是正常的。
    只有"肩线以上、人物之外"的区域才必须是纯背景。
    """
    h, w, _ = rgb.shape
    t = max(2, int(min(h, w) * frac))
    lim = max(t, int(h * height_limit))
    parts = []
    if "top" in sides:
        parts.append(rgb[:t, :].reshape(-1, 3))
    if "bottom" in sides:
        parts.append(rgb[-t:, :].reshape(-1, 3))
    if "left" in sides:
        parts.append(rgb[:lim, :t].reshape(-1, 3))
    if "right" in sides:
        parts.append(rgb[:lim, -t:].reshape(-1, 3))
    if not parts:
        raise ValueError("sides 不能为空")
    return np.concatenate(parts)


def _color_distance(px: np.ndarray, color) -> np.ndarray:
    return np.linalg.norm(px - np.asarray(color, dtype=np.float32).reshape(1, 3), axis=1)


def check_background_ratio(rgb: np.ndarray, checks: dict, bg_color=None) -> Finding:
    """边框上"属于目标底色"的像素占比。比单纯算标准差更贴近真实退件原因。"""
    tol = float(checks.get("bg_color_tolerance", 40))
    min_ratio = float(checks.get("bg_border_ratio", 0.95))
    border = border_pixels(rgb)
    if bg_color is None:
        std = float(border.std(axis=0).mean())
        limit = float(checks.get("bg_uniform_std", 3.0))
        return Finding("ID-01", "背景纯色度", std <= limit, std, f"≤ {limit}", f"边框标准差 {std:.2f}")

    close = _color_distance(border, bg_color) <= tol
    ratio = float(close.mean())
    return Finding(
        "ID-01", "背景覆盖率", ratio >= min_ratio, ratio, f"≥ {min_ratio}",
        f"边框 {ratio*100:.1f}% 是目标底色（±{tol:.0f}）",
    )


def check_face_ratio(rgb: np.ndarray, face_bbox, checks: dict) -> Finding:
    cfg = checks.get("face_ratio") or {}
    lo, hi = float(cfg.get("min", 0.45)), float(cfg.get("max", 0.60))
    if face_bbox is None:
        return Finding("ID-02", "人脸占比", False, None, f"{lo}~{hi}", "没有检测到人脸")
    h = rgb.shape[0]
    ratio = (face_bbox[3] - face_bbox[1]) / max(1, h)
    return Finding(
        "ID-02", "人脸占比", lo <= ratio <= hi, ratio, f"{lo}~{hi}",
        f"脸高占画面 {ratio:.2f}",
    )


def check_head_margin(rgb: np.ndarray, face_bbox, checks: dict) -> Finding:
    cfg = checks.get("head_margin") or {}
    lo, hi = float(cfg.get("min", 0.08)), float(cfg.get("max", 0.15))
    if face_bbox is None:
        return Finding("ID-03", "头顶留白", False, None, f"{lo}~{hi}", "没有检测到人脸")
    h = rgb.shape[0]
    margin = face_bbox[1] / max(1, h)
    return Finding(
        "ID-03", "头顶留白", lo <= margin <= hi, margin, f"{lo}~{hi}",
        f"头顶到图顶 {margin:.2f}",
    )


def check_sharpness(rgb: np.ndarray, checks: dict) -> Finding:
    limit = float(checks.get("sharpness", {}).get("min", 40))
    val = sharpness(rgb)
    return Finding("ID-04", "清晰度", val >= limit, val, f"≥ {limit}", f"拉普拉斯方差 {val:.1f}")


def check_background_evenness(rgb: np.ndarray, checks: dict, bg_color=None) -> Finding:
    limit = float(checks.get("bg_brightness_range", 12))
    border = border_pixels(rgb)
    lum = border @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    if bg_color is not None:
        close = _color_distance(border, bg_color) <= float(checks.get("bg_color_tolerance", 40))
        if close.sum() > 100:
            lum = lum[close]
    rng = float(lum.max() - lum.min())
    return Finding(
        "ID-05", "背景无阴影/光斑", rng <= limit, rng, f"≤ {limit}",
        f"背景亮度极差 {rng:.1f}",
    )


def check_fg_bg_contrast(rgb: np.ndarray, face_bbox, checks: dict, bg_color=None) -> Finding:
    limit = float(checks.get("fg_bg_contrast", 60))
    border = border_pixels(rgb)
    bg_mean = border.mean(axis=0)
    if face_bbox is None:
        return Finding("ID-06", "人物与背景反差", False, None, f"≥ {limit}", "没有检测到人脸")
    x1, y1, x2, y2 = face_bbox
    face = rgb[max(0, y1):max(1, y2), max(0, x1):max(1, x2)].reshape(-1, 3)
    face_mean = face.mean(axis=0)
    diff = float(np.linalg.norm(face_mean - bg_mean))
    return Finding(
        "ID-06", "人物与背景反差", diff >= limit, diff, f"≥ {limit}",
        f"人脸与背景色彩距离 {diff:.1f}",
    )


# ---------------------------------------------------------------- 入口


def evaluate(path: str | Path, face_bbox, checks: dict, bg_color=None) -> Report:
    rgb = _rgb(path)
    report = Report()
    report.findings = [
        check_background_ratio(rgb, checks, bg_color),
        check_face_ratio(rgb, face_bbox, checks),
        check_head_margin(rgb, face_bbox, checks),
        check_sharpness(rgb, checks),
        check_background_evenness(rgb, checks, bg_color),
        check_fg_bg_contrast(rgb, face_bbox, checks, bg_color),
    ]
    return report
