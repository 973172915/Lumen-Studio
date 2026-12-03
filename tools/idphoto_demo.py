"""D1 端到端验证：抠图结果 -> 三种底色的证件照 -> 合规报告 -> 相纸排版。

用法：
    python tools/idphoto_demo.py out/_in/woman_rgba.png out/_id
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumen.compliance import evaluate as compliance_evaluate  # noqa: E402
from lumen.spec import (  # noqa: E402
    build_sheet,
    detect_head_bbox,
    load_spec,
    plan_crop,
    render_idphoto,
    save_jpeg,
)


def main() -> int:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "out/_in/woman_rgba.png")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "out/_id")
    out.mkdir(parents=True, exist_ok=True)

    spec = load_spec(ROOT / "configs" / "idphoto.yaml")
    from PIL import Image

    with Image.open(src) as im:
        img = im.convert("RGBA")
        head, detector = detect_head_bbox(img.convert("RGB"))
        print(f"源图 {img.size}，头部框 {head}（检测器: {detector}）")

        size = spec.size("one_inch")
        plan = plan_crop(
            img.size, head, (size.w, size.h),
            face_ratio=spec.composition.face_ratio,
            head_margin=spec.composition.head_margin,
        )
        print(f"裁剪框 {plan.box}（被边界夹住={plan.clamped}），输出 {plan.target}")

        results = []
        for bg_name in ("white", "blue", "red"):
            bg = spec.background(bg_name)
            photo = render_idphoto(img, plan, bg, dpi=size.dpi)
            dest = save_jpeg(photo, out / f"idphoto_{bg_name}.jpg", dpi=size.dpi)
            report = compliance_evaluate(dest, plan.face_out, spec.checks, bg_color=bg)
            results.append((bg_name, dest, report))
            print(f"\n[{bg_name}] {dest.name}  合规 {report.score:.0f} 分  {'通过' if report.passed else '未通过'}")
            for f in report.findings:
                mark = "OK " if f.passed else "!! "
                print(f"   {mark}{f.name}: {f.detail}（阈值 {f.threshold}）")

        (out / "compliance.json").write_text(
            json.dumps(
                {name: rep.as_dict() for name, _, rep in results},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )

        photos = [render_idphoto(img, plan, spec.background(bg_name), dpi=size.dpi)
                  for bg_name in ("white", "white", "blue", "blue", "red", "red")]
        sheet = build_sheet(photos, paper_mm=tuple(spec.sheet.get("paper_mm", [152, 102])),
                            dpi=int(spec.sheet.get("dpi", 300)),
                            gap_px=int(spec.sheet.get("gap_px", 20)),
                            margin_px=int(spec.sheet.get("margin_px", 30)))
        sheet_path = out / "sheet_6inch.jpg"
        save_jpeg(sheet, sheet_path, dpi=int(spec.sheet.get("dpi", 300)))
        print(f"\n相纸排版: {sheet_path}  {sheet.size}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
