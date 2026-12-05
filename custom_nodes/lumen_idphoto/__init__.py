"""Lumen 证件照出片节点：在 ComfyUI 里一键完成「裁剪 → 规格化 → 合规校验」。

为什么做成节点：
- 手动在 ComfyUI 里配「按人脸框裁剪到 295×413」几乎不可能对（没有这种节点）；
- 而规格（一寸/二寸、底色、留白）和校验规则已经在引擎里写好了，节点直接复用，
  保证"人在 ComfyUI 里看到的"和"引擎跑出来的"完全一致（同一份 idphoto.yaml）。

依赖：opencv（人脸检测）、Pillow、numpy；以及 lumen 仓库里的 spec/compliance 模块。
仓库位置用环境变量 LUMEN_REPO 指定，默认 F:\portfolio\lumen。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(os.environ.get("LUMEN_REPO", r"F:\portfolio\lumen"))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CONFIG = Path(os.environ.get("LUMEN_IDPHOTO_CONFIG", str(REPO / "configs" / "idphoto.yaml")))

try:
    from lumen.compliance import evaluate as compliance_evaluate
    from lumen.spec.geometry import (
        detect_head_bbox,
        load_spec,
        plan_crop,
        render_idphoto,
        save_jpeg,
    )

    SPEC = load_spec(CONFIG)
    _IMPORT_ERROR = None
except Exception as exc:  # 让节点仍然能加载，只在执行时报清楚原因
    SPEC = None
    _IMPORT_ERROR = exc


def _to_pil(tensor) -> Image.Image:
    arr = (tensor.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def _to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)


class LumenIDPhoto:
    """Lumen 证件照出片"""

    @classmethod
    def INPUT_TYPES(cls):
        sizes = list(SPEC.sizes.keys()) if SPEC else ["one_inch"]
        bgs = list(SPEC.backgrounds.keys()) if SPEC else ["blue"]
        return {
            "required": {
                "image": ("IMAGE",),
                "size": (sizes, {"default": sizes[0]}),
                "bg": (bgs, {"default": "blue" if "blue" in bgs else bgs[0]}),
                "save_jpg": (["enable", "disable"], {"default": "enable"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "run"
    CATEGORY = "lumen"

    def run(self, image, size, bg, save_jpg="enable"):
        if SPEC is None:
            raise RuntimeError(f"证件照规格/合规模块导入失败：{_IMPORT_ERROR}")

        size_spec = SPEC.size(size)
        bg_rgb = SPEC.background(bg)

        out_images, reports = [], []
        for i in range(image.shape[0]):
            pil = _to_pil(image[i]).convert("RGBA")
            head, detector = detect_head_bbox(pil.convert("RGB"))
            plan = plan_crop(
                pil.size, head, (size_spec.w, size_spec.h),
                face_ratio=SPEC.composition.face_ratio,
                head_margin=SPEC.composition.head_margin,
            )
            photo = render_idphoto(pil, plan, bg_rgb, dpi=size_spec.dpi)

            dest = None
            if save_jpg == "enable":
                try:
                    import folder_paths

                    out_dir = Path(folder_paths.get_output_directory()) / "lumen" / "idphoto"
                except Exception:
                    out_dir = Path.cwd() / "lumen_idphoto_out"
                out_dir.mkdir(parents=True, exist_ok=True)
                dest = out_dir / f"idphoto_{size}_{bg}_{int(time.time() * 1000) % 1000000}.jpg"
                save_jpeg(photo, dest, dpi=size_spec.dpi)

            if dest is not None:
                report = compliance_evaluate(
                    dest, plan.face_out, SPEC.checks, bg_color=bg_rgb
                )
            else:
                report = None

            lines = [f"[Lumen 证件照] {size} · {bg} · {size_spec.w}x{size_spec.h} · 检测器={detector}"]
            if dest is not None:
                lines.append(f"输出：{dest}")
            if report is not None:
                verdict = "通过" if report.passed else "未通过"
                lines.append(f"合规：{report.score:.0f} 分（{verdict}）")
                for f in report.findings:
                    lines.append(f"  {'OK ' if f.passed else '!! '}{f.name}: {f.detail}")
            text = "\n".join(lines)
            print(text, flush=True)   # 直接打到 ComfyUI 控制台
            if dest is not None:
                try:  # 同时落一份 txt，方便在资源管理器里直接看
                    Path(dest).with_suffix(".txt").write_text(text, encoding="utf-8")
                except Exception:
                    pass

            out_images.append(_to_tensor(photo))
            reports.append(text)

        return (torch.stack(out_images, dim=0), "\n\n".join(reports))


NODE_CLASS_MAPPINGS = {"LumenIDPhoto": LumenIDPhoto}
NODE_DISPLAY_NAME_MAPPINGS = {"LumenIDPhoto": "Lumen 证件照出片"}
