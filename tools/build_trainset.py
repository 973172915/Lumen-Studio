"""从清洗结果里构建 LoRA 训练集（kohya 目录结构）。

做三件事：
1. 从指定风格簇里挑"最靠近簇心"的 N 张（二次收紧，保证风格一致）；
2. 统一缩放到训练分辨率，生成 caption（触发词 + 原图描述前一句）；
3. 切 train/val，写出 kohya 能直接读的 dataset.toml。

用法：
    python tools/build_trainset.py --cluster 0 --top 28 --size 512
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumen.data import ImageRecord, style_matrix  # noqa: E402


def load_records(csv_path: Path) -> list[ImageRecord]:
    rows = []
    with csv_path.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                ImageRecord(
                    name=row["name"], path=row["path"],
                    width=int(row["width"]), height=int(row["height"]),
                    bytes=int(row["bytes"]), aspect=float(row["aspect"]),
                    brightness=float(row["brightness"]), contrast=float(row["contrast"]),
                    saturation=float(row["saturation"]), warmth=float(row["warmth"]),
                    sharpness=float(row["sharpness"]), phash=row["phash"],
                    cluster=int(row["cluster"]), duplicate_of=row["duplicate_of"],
                    keep=row["keep"].strip().lower() in ("true", "1", "yes"),
                    reason=row["reason"],
                )
            )
    return rows


def load_captions(metadata_path: Path) -> dict[str, str]:
    """原数据集给的图注：按文件名主干匹配（37.png ↔ 37.jpg）。"""
    captions: dict[str, str] = {}
    if not metadata_path.exists():
        return captions
    for line in metadata_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        stem = Path(row["image"]["path"]).stem
        text = str(row.get("text", "")).strip()
        if text:
            captions[stem] = text
    return captions


def short_caption(text: str, max_words: int = 22) -> str:
    """把长段描述压成一句（kohya 的 caption 越短越稳）。"""
    if not text:
        return ""
    first = text.split(". ")[0].strip().rstrip(".")
    words = first.split()
    return " ".join(words[:max_words])


def resize_short_side(image: Image.Image, size: int) -> Image.Image:
    w, h = image.size
    scale = size / min(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    # 训练尺寸取 8 的倍数，避免后续 VAE 再裁
    nw, nh = (nw // 8) * 8, (nh // 8) * 8
    return image.resize((max(8, nw), max(8, nh)), Image.LANCZOS)


def main() -> int:
    p = argparse.ArgumentParser(description="构建 LoRA 训练集")
    p.add_argument("--clean", default="data/fashion/clean", help="清洗产物目录")
    p.add_argument("--out", default="data/fashion/train", help="训练集输出目录")
    p.add_argument("--raw", default="data/fashion/raw", help="原始图片目录（读图用）")
    p.add_argument("--metadata", default="data/fashion/metadata.jsonl")
    p.add_argument("--cluster", type=int, default=0, help="用哪个风格簇")
    p.add_argument("--top", type=int, default=28, help="挑最靠近簇心的前 N 张")
    p.add_argument("--size", type=int, default=512, help="短边缩放到多少")
    p.add_argument("--trigger", default="lumensty", help="触发词")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--lr", default="1e-4")
    args = p.parse_args()

    clean = Path(args.clean)
    out = Path(args.out)
    records = [r for r in load_records(clean / "dataset.csv") if r.keep]
    if not records:
        print("没有可用记录，先跑 tools/clean_dataset.py")
        return 2

    pool = [r for r in records if r.cluster == args.cluster]
    if not pool:
        print(f"簇 {args.cluster} 没有图片；可用簇：{sorted({r.cluster for r in records})}")
        return 2

    # 二次收紧：按到簇心的距离排序
    x = style_matrix(pool, Path(args.raw))
    center = x.mean(axis=0)
    dist = np.linalg.norm(x - center, axis=1)
    order = np.argsort(dist)
    chosen = [pool[i] for i in order[: min(args.top, len(pool))]]
    print(f"簇 {args.cluster} 共 {len(pool)} 张，按簇心距离取前 {len(chosen)} 张")

    captions = load_captions(Path(args.metadata))
    n_val = max(1, int(round(len(chosen) * args.val_ratio)))
    stride = max(1, len(chosen) // n_val)
    val_set = set(range(0, len(chosen), stride))
    while len(val_set) > n_val:          # set 不能切片，多出来的从大的开始丢
        val_set.discard(max(val_set))

    for sub in ("images", "val"):
        d = out / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    written = 0
    for idx, rec in enumerate(chosen):
        src = Path(rec.path)
        with Image.open(src) as im:
            im = im.convert("RGB")
            resized = resize_short_side(im, args.size)
        stem = f"{args.cluster}_{idx:03d}"
        target_dir = out / ("val" if idx in val_set else "images")
        dest = target_dir / f"{stem}.png"
        resized.save(dest)
        caption = short_caption(captions.get(Path(rec.name).stem, ""))
        text = f"{args.trigger}, fashion editorial photo of a woman"
        if caption:
            text += f", {caption}"
        dest.with_suffix(".txt").write_text(text, encoding="utf-8")
        written += 1

    n_train = written - len(val_set)
    # kohya 的 dataset.toml 只描述数据集；训练参数走命令行。
    # val 不放进 toml：否则会被当成训练数据重复学一遍。
    (out / "dataset.toml").write_text(
        "\n".join([
            "[general]",
            'caption_extension = ".txt"',
            "shuffle_caption = false",
            "keep_tokens = 1",
            "",
            "[[datasets]]",
            f"resolution = {args.size}",   # kohya 要单个整数或 [w, h]；"512, 512" 不是合法 TOML
            "batch_size = 2",
            "enable_bucket = true",
            "min_bucket_reso = 256",
            "max_bucket_reso = 1024",
            "",
            "  [[datasets.subsets]]",
            f'  image_dir = "{(out / "images").resolve().as_posix()}"',
            "  num_repeats = 10",
        ]) + "\n",
        encoding="utf-8",
        newline="\n",   # 避免 Windows 下写出 CRLF（云上用 sed 处理会踩坑）
    )

    train_cmd = (
        "accelerate launch --num_cpu_threads_per_process 8 train_network.py \\\n"
        "  --config_file /root/train/dataset.toml \\\n"
        "  --pretrained_model_name_or_path /root/models/v1-5-pruned-emaonly.safetensors \\\n"
        "  --output_dir /root/out --output_name fashion_style_v1 \\\n"
        f"  --network_module networks.lora --network_dim {args.rank} --network_alpha 8 \\\n"
        f"  --learning_rate {args.lr} --max_train_steps {args.steps} \\\n"
        "  --save_every_n_steps 250 --mixed_precision fp16 --save_model_as safetensors \\\n"
        "  --optimizer_type AdamW8bit --lr_scheduler cosine --lr_warmup_steps 50"
    )

    (out / "README.md").write_text(
        "\n".join([
            "# 时尚写真 LoRA 训练集",
            "",
            f"- 风格簇：{args.cluster}（从 {len(pool)} 张里取最一致的 {len(chosen)} 张）",
            f"- 训练分辨率：短边 {args.size}（宽高取 8 的倍数）",
            f"- 触发词：`{args.trigger}`",
            f"- train **{n_train}** / val **{len(val_set)}**（val 只用于训练后对比，不进训练集）",
            "",
            "## 目录",
            "",
            "```",
            "train/",
            "├── images/   train 图 + 同名 .txt caption",
            "├── val/      val 图 + 同名 .txt（训练后对比用）",
            "└── dataset.toml",
            "```",
            "",
            "## 训练命令（云端 4090，约 20~40 分钟）",
            "",
            "```bash",
            train_cmd,
            "```",
        ]) + "\n",
        encoding="utf-8",
    )

    print(f"写出 {written} 张（train {n_train} / val {len(val_set)}）")
    print(f"目录：{out}")
    print(f"配置：{out / 'dataset.toml'}")
    print("\n训练命令（云端执行）：")
    print(train_cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
