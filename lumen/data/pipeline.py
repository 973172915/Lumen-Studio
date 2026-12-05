"""数据集清洗与风格聚类：LoRA 训练前的"数据准备"阶段。

对应岗位里的"数据清洗"：分辨率归一、去重、质量过滤、风格聚类、生成报告。
全部是纯 numpy/PIL 实现，不引入额外依赖（方便在任何机器上跑）。
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# ---------------------------------------------------------------- 基础度量


@dataclass
class ImageRecord:
    name: str
    path: str
    width: int = 0
    height: int = 0
    bytes: int = 0
    aspect: float = 1.0
    brightness: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    warmth: float = 0.0
    sharpness: float = 0.0
    phash: str = ""
    cluster: int = -1
    duplicate_of: str = ""
    keep: bool = True
    reason: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n).reshape(-1, 1)
    i = np.arange(n).reshape(1, -1)
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    m[0, :] /= np.sqrt(2.0)
    return m


_DCT32 = _dct_matrix(32)


def phash(image: Image.Image, hash_size: int = 8, highfreq: int = 32) -> str:
    """感知哈希：缩放到 32x32 → DCT → 取左上 8x8 → 与中位数比较 → 64 bit。"""
    gray = image.convert("L").resize((highfreq, highfreq), Image.LANCZOS)
    arr = np.asarray(gray, dtype=np.float64)
    d = _DCT32 @ arr @ _DCT32.T
    low = d[:hash_size, :hash_size]
    median = np.median(low[1:, :])          # 去掉直流分量
    bits = (low > median).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


def hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def quality_metrics(image: Image.Image) -> dict:
    """亮度/对比度/饱和度/冷暖/清晰度（都能用来判"糊了/太暗/过曝"）。"""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    lum = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114

    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)

    lap = (
        -4.0 * lum
        + np.roll(lum, 1, axis=0) + np.roll(lum, -1, axis=0)
        + np.roll(lum, 1, axis=1) + np.roll(lum, -1, axis=1)
    )
    return {
        "brightness": float(lum.mean()),
        "contrast": float(lum.std()),
        "saturation": float(sat.mean()),
        "warmth": float((rgb[..., 0].mean() - rgb[..., 2].mean())),
        "sharpness": float(lap.var()) * 1e4,
    }


def hue_histogram(image: Image.Image, bins: int = 8) -> np.ndarray:
    """色相分布（按饱和度加权），用来区分"暖调/冷调/低饱和"。"""
    hsv = np.asarray(image.convert("HSV"), dtype=np.float32) / 255.0
    hue = (hsv[..., 0] * bins).astype(int).clip(0, bins - 1)
    sat = hsv[..., 1]
    hist = np.bincount(hue.ravel(), weights=sat.ravel(), minlength=bins).astype(np.float64)
    total = hist.sum()
    return hist / total if total > 0 else np.full(bins, 1.0 / bins)


# ---------------------------------------------------------------- 扫描与去重


def scan(raw_dir: str | Path, *, max_side: int = 1600) -> list[ImageRecord]:
    raw_dir = Path(raw_dir)
    records: list[ImageRecord] = []
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                w, h = im.size
                thumb = im.copy()
                thumb.thumbnail((max_side, max_side), Image.LANCZOS)
                metrics = quality_metrics(thumb)
                rec = ImageRecord(
                    name=path.name, path=str(path), width=w, height=h,
                    bytes=path.stat().st_size, aspect=round(w / h, 4),
                    phash=phash(thumb), **metrics,
                )
        except Exception as exc:  # 坏图不算数据
            rec = ImageRecord(name=path.name, path=str(path), keep=False,
                              reason=f"读取失败: {type(exc).__name__}")
        records.append(rec)
    return records


def mark_duplicates(records: list[ImageRecord], *, threshold: int = 6) -> int:
    """pHash 汉明距离 ≤ threshold 判为重复，保留字节最大的那张。"""
    alive = [r for r in records if r.keep and r.phash]
    alive.sort(key=lambda r: r.bytes, reverse=True)
    removed = 0
    kept: list[ImageRecord] = []
    for rec in alive:
        dup = next((k for k in kept if hamming(rec.phash, k.phash) <= threshold), None)
        if dup is not None:
            rec.keep = False
            rec.duplicate_of = dup.name
            rec.reason = f"重复（与 {dup.name} 距离 {hamming(rec.phash, dup.phash)}）"
            removed += 1
        else:
            kept.append(rec)
    return removed


def apply_quality_rules(
    records: list[ImageRecord],
    *,
    min_short_side: int = 512,
    min_sharpness: float = 8.0,
    min_brightness: float = 0.12,
    max_brightness: float = 0.92,
) -> list[ImageRecord]:
    """质量过滤：太小、太糊、太暗、过曝的都标掉（不删文件，只标记）。"""
    rejects = []
    for rec in records:
        if not rec.keep:
            continue
        short = min(rec.width, rec.height)
        if short < min_short_side:
            rec.keep, rec.reason = False, f"分辨率太小（短边 {short}）"
        elif rec.sharpness < min_sharpness:
            rec.keep, rec.reason = False, f"太糊（清晰度 {rec.sharpness:.1f}）"
        elif rec.brightness < min_brightness:
            rec.keep, rec.reason = False, f"太暗（亮度 {rec.brightness:.2f}）"
        elif rec.brightness > max_brightness:
            rec.keep, rec.reason = False, f"过曝（亮度 {rec.brightness:.2f}）"
        if not rec.keep:
            rejects.append(rec)
    return rejects


# ---------------------------------------------------------------- 聚类


def style_matrix(records: list[ImageRecord], raw_dir: str | Path) -> np.ndarray:
    """风格特征：光度统计 + 色相分布，做 z-score 标准化。"""
    feats = []
    for rec in records:
        with Image.open(rec.path) as im:
            im = im.convert("RGB")
            im.thumbnail((768, 768), Image.LANCZOS)
            hist = hue_histogram(im)
        feats.append(np.concatenate([
            [rec.brightness, rec.contrast, rec.saturation, rec.warmth,
             np.log1p(rec.sharpness) / 10.0],
            hist,
        ]))
    x = np.asarray(feats, dtype=np.float64)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (x - mu) / sd


def kmeans(x: np.ndarray, k: int, *, iters: int = 100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """极简 KMeans（k-means++ 初始化），避免为了聚类引入 sklearn。"""
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    k = max(1, min(k, n))

    centers = [x[rng.integers(n)]]
    for _ in range(k - 1):
        d2 = np.min(((x[:, None, :] - np.asarray(centers)[None, :, :]) ** 2).sum(axis=2), axis=1)
        total = d2.sum()
        probs = d2 / total if total > 0 else np.full(n, 1.0 / n)
        centers.append(x[rng.choice(n, p=probs)])
    c = np.asarray(centers)

    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        d = ((x[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
        new_labels = d.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            if np.any(labels == j):
                c[j] = x[labels == j].mean(axis=0)
    return labels, c


def cluster_records(records: list[ImageRecord], raw_dir: str | Path, k: int = 4) -> dict[int, list[ImageRecord]]:
    alive = [r for r in records if r.keep]
    if len(alive) < 2:
        return {0: alive}
    x = style_matrix(alive, raw_dir)
    labels, _ = kmeans(x, k)
    groups: dict[int, list[ImageRecord]] = {}
    for rec, lab in zip(alive, labels):
        rec.cluster = int(lab)
        groups.setdefault(int(lab), []).append(rec)
    # 按簇大小排序重编号，方便报告阅读
    ordered = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    remap = {old: i for i, (old, _) in enumerate(ordered)}
    for rec in alive:
        rec.cluster = remap[rec.cluster]
    return {remap[old]: items for old, items in ordered}


# ---------------------------------------------------------------- 产出


def contact_sheet(records: list[ImageRecord], dest: str | Path, *, cols: int = 5, tile: int = 240) -> Path:
    imgs = []
    for rec in records:
        try:
            with Image.open(rec.path) as im:
                im = im.convert("RGB")
                im.thumbnail((tile, tile), Image.LANCZOS)
                imgs.append(im.copy())
        except Exception:
            continue
    if not imgs:
        imgs = [Image.new("RGB", (tile, tile), (30, 30, 30))]
    rows = (len(imgs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), (16, 16, 18))
    for idx, im in enumerate(imgs):
        x = (idx % cols) * tile + (tile - im.width) // 2
        y = (idx // cols) * tile + (tile - im.height) // 2
        sheet.paste(im, (x, y))
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, quality=88)
    return dest


def export_csv(records: list[ImageRecord], dest: str | Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ImageRecord("", "").as_dict().keys()))
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.as_dict())
    return dest


def write_report(
    records: list[ImageRecord],
    groups: dict[int, list[ImageRecord]],
    dest: str | Path,
    *,
    sheets: dict[int, str] | None = None,
    source: str = "",
) -> Path:
    total = len(records)
    kept = [r for r in records if r.keep]
    dups = [r for r in records if r.duplicate_of]
    rejected = [r for r in records if not r.keep and not r.duplicate_of]

    aspects = [r.aspect for r in kept] or [1.0]
    shorts = [min(r.width, r.height) for r in kept] or [0]

    lines = [
        "# 数据集清洗报告",
        "",
        f"- 来源：{source or '（未注明）'}",
        f"- 原始图片：**{total}** 张",
        f"- 去重剔除：**{len(dups)}** 张",
        f"- 质量剔除：**{len(rejected)}** 张",
        f"- **可用：{len(kept)}** 张",
        "",
        "## 分辨率",
        "",
        f"- 短边范围：{min(shorts)} ~ {max(shorts)} px（中位 {int(np.median(shorts))}）",
        f"- 宽高比范围：{min(aspects):.2f} ~ {max(aspects):.2f}（中位 {float(np.median(aspects)):.2f}）",
        "",
        "## 风格聚类",
        "",
        "| 簇 | 数量 | 平均亮度 | 平均对比 | 平均饱和 | 冷暖 | 缩略图 |",
        "|---|---|---|---|---|---|---|",
    ]
    for cid, items in groups.items():
        b = np.mean([r.brightness for r in items])
        c = np.mean([r.contrast for r in items])
        s = np.mean([r.saturation for r in items])
        w = np.mean([r.warmth for r in items])
        sheet = (sheets or {}).get(cid, "")
        lines.append(
            f"| {cid} | {len(items)} | {b:.2f} | {c:.2f} | {s:.2f} | {'暖' if w > 0 else '冷'} | {sheet} |"
        )

    if dups:
        lines += ["", "## 重复项", ""]
        for r in dups[:20]:
            lines.append(f"- `{r.name}` → {r.reason}")
    if rejected:
        lines += ["", "## 质量剔除", ""]
        for r in rejected[:20]:
            lines.append(f"- `{r.name}` → {r.reason}")

    lines += [
        "",
        "## 下一步",
        "",
        "1. 挑一个风格簇（数量 ≥ 30 且内部一致）作为训练集；",
        "2. 统一缩放到 512/768 短边，配 caption（触发词 + 简短描述）；",
        "3. 切分 train/val（90/10），记录 val loss。",
    ]

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest
