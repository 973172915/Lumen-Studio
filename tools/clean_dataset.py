"""数据集清洗 CLI：扫描 → 去重 → 质量过滤 → 风格聚类 → 报告。

用法：
    python tools/clean_dataset.py --raw data/fashion/raw --out data/fashion/clean --k 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumen.data import (  # noqa: E402
    apply_quality_rules,
    cluster_records,
    contact_sheet,
    export_csv,
    mark_duplicates,
    scan,
    write_report,
)


def main() -> int:
    p = argparse.ArgumentParser(description="数据集清洗与风格聚类")
    p.add_argument("--raw", default="data/fashion/raw", help="原始图片目录")
    p.add_argument("--out", default="data/fashion/clean", help="清洗产物目录")
    p.add_argument("--k", type=int, default=4, help="风格聚类簇数")
    p.add_argument("--dup-threshold", type=int, default=6, help="pHash 判重阈值（汉明距离）")
    p.add_argument("--min-short", type=int, default=512, help="短边下限")
    p.add_argument("--min-sharpness", type=float, default=8.0, help="清晰度下限")
    args = p.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    if not raw.exists():
        print(f"目录不存在：{raw}")
        return 2

    print(f"[1/5] 扫描 {raw} …")
    records = scan(raw)
    print(f"      找到 {len(records)} 张")

    print("[2/5] 去重（pHash）…")
    dups = mark_duplicates(records, threshold=args.dup_threshold)
    print(f"      剔除重复 {dups} 张")

    print("[3/5] 质量过滤 …")
    rejects = apply_quality_rules(
        records, min_short_side=args.min_short, min_sharpness=args.min_sharpness
    )
    print(f"      剔除低质 {len(rejects)} 张")

    kept = [r for r in records if r.keep]
    print(f"      可用 {len(kept)} 张")

    print(f"[4/5] 风格聚类 k={args.k} …")
    groups = cluster_records(records, raw, k=args.k)
    sheets = {}
    for cid, items in groups.items():
        dest = out / f"cluster_{cid}.jpg"
        contact_sheet(items, dest)
        sheets[cid] = dest.name
        print(f"      簇 {cid}: {len(items)} 张 -> {dest.name}")

    print("[5/5] 写报告与清单 …")
    export_csv(records, out / "dataset.csv")
    report = write_report(
        records, groups, out / "dataset_report.md", sheets=sheets,
        source=str(raw),
    )
    print(f"      报告：{report}")
    print(f"      清单：{out / 'dataset.csv'}")

    # 统计各簇的可用训练量
    print("\n各簇规模（训练集建议 ≥ 30 张同一簇）：")
    for cid, items in groups.items():
        print(f"  簇 {cid}: {len(items)} 张")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
