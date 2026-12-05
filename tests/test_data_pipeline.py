"""数据清洗管线的测试（纯 numpy/PIL，快）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from lumen.data import (
    apply_quality_rules,
    cluster_records,
    contact_sheet,
    hamming,
    kmeans,
    mark_duplicates,
    phash,
    quality_metrics,
    scan,
    write_report,
)


def _gradient(size=(640, 800), warm: bool = True) -> Image.Image:
    """带结构的测试图：渐变底 + 固定色块（纯渐变太平滑，pHash 不稳定）。"""
    w, h = size
    x = np.linspace(0, 255, w, dtype=np.float32)[None, :].repeat(h, axis=0)
    y = np.linspace(0, 255, h, dtype=np.float32)[:, None].repeat(w, axis=1)
    r = x if warm else y
    g = y
    b = y if warm else x
    img = Image.fromarray(np.dstack([r, g, b]).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    d.rectangle([w * 0.1, h * 0.1, w * 0.45, h * 0.4], fill=(240, 60, 60) if warm else (40, 80, 220))
    d.rectangle([w * 0.5, h * 0.5, w * 0.9, h * 0.85], fill=(30, 30, 30) if warm else (230, 230, 230))
    d.ellipse([w * 0.55, h * 0.1, w * 0.85, h * 0.35], fill=(250, 240, 120) if warm else (120, 240, 250))
    return img


def test_phash_is_resize_invariant(tmp_path: Path):
    img = _gradient()
    small = img.resize((320, 400), Image.LANCZOS)
    assert hamming(phash(img), phash(small)) <= 2


def test_phash_discriminates_different_images():
    a = _gradient(warm=True)
    b = _gradient(warm=False)
    assert hamming(phash(a), phash(b)) > 10


def test_duplicate_detection(tmp_path: Path):
    img = _gradient()
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "a_copy.jpg"
    img.save(p1)
    img.save(p2, quality=92)

    records = scan(tmp_path)
    assert len(records) == 2
    removed = mark_duplicates(records, threshold=6)
    assert removed == 1
    dup = next(r for r in records if r.duplicate_of)
    assert dup.reason.startswith("重复")


def test_quality_metrics_blur_lowers_sharpness():
    img = _gradient()
    sharp = quality_metrics(img)
    blurred = quality_metrics(img.filter(ImageFilter.GaussianBlur(6)))
    assert sharp["sharpness"] > blurred["sharpness"]


def test_quality_rules_reject_small_images(tmp_path: Path):
    small = _gradient((200, 200))
    small.save(tmp_path / "small.png")
    records = scan(tmp_path)
    rejects = apply_quality_rules(records, min_short_side=512)
    assert len(rejects) == 1
    assert "分辨率太小" in rejects[0].reason


def test_kmeans_separates_two_blobs():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.3, (30, 4))
    b = rng.normal(6, 0.3, (30, 4))
    x = np.vstack([a, b])
    labels, _ = kmeans(x, 2)
    # 不假设哪个簇是 0：只要两撮各自纯，且彼此不同
    assert len(set(labels[:30].tolist())) == 1
    assert len(set(labels[30:].tolist())) == 1
    assert labels[0] != labels[30]


def test_cluster_and_report(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    # 两撮风格：暖调高饱和、冷调低饱和
    for i in range(4):
        _gradient(warm=True).save(raw / f"warm_{i}.png")
        _gradient(warm=False).save(raw / f"cool_{i}.png")

    records = scan(raw)
    mark_duplicates(records, threshold=6)
    for i in range(4):
        records[i].keep = True   # 同风格内本来就相似，测试里不删
    groups = cluster_records(records, raw, k=2)
    assert sum(len(v) for v in groups.values()) == len([r for r in records if r.keep])

    sheet = contact_sheet(records, tmp_path / "sheet.jpg")
    assert sheet.exists() and sheet.stat().st_size > 0

    report = write_report(records, groups, tmp_path / "report.md")
    text = report.read_text(encoding="utf-8")
    assert "# 数据集清洗报告" in text
    assert "风格聚类" in text
