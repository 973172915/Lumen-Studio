"""Lumen 抠图节点：把 rembg 包成 ComfyUI 节点。

为什么自己写这 60 行，而不是装别人的节点包：
- 现成的 rembg 节点多数只支持到 Python 3.11/3.12，这台机器是 3.13；
- 我们只需要一个能力（出 alpha + 背景遮罩），不需要一整个节点包；
- 依赖只有 `rembg`（底层 onnxruntime），装坏了也容易回滚。

输出约定：
- IMAGE：抠图后的图（背景透明 → 转成黑底 RGB，便于后续 inpaint）
- MASK ：**背景遮罩**（1 = 背景，要重绘），刚好接 VAE编码（局部重绘）的 mask
"""

from __future__ import annotations

import numpy as np
import torch

try:
    from rembg import new_session, remove
except Exception as exc:  # pragma: no cover - 依赖缺失时不该让整个 ComfyUI 起不来
    new_session = None
    remove = None
    _IMPORT_ERROR = exc

MODELS = ["isnet-general-use", "u2net", "u2net_human_seg", "isnet-anime", "birefnet-general"]

# 证件照常用底色；black = 不合成（保留抠图感）
BG_COLORS: dict[str, tuple[int, int, int]] = {
    "white": (255, 255, 255),
    "gray": (200, 200, 200),
    "blue": (67, 142, 219),
    "red": (214, 0, 27),
    "black": (0, 0, 0),
}

_SESSIONS: dict[str, object] = {}


def _session(model: str):
    if new_session is None:
        raise RuntimeError(f"rembg 未安装或导入失败：{_IMPORT_ERROR}")
    if model not in _SESSIONS:
        _SESSIONS[model] = new_session(model)
    return _SESSIONS[model]


class LumenMatte:
    """Lumen 抠图（rembg）"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": (MODELS,),
                "alpha_matting": (["disable", "enable"], {"default": "disable"}),
                "mask_mode": (["background", "foreground"], {"default": "background"}),
                "bg_color": (list(BG_COLORS.keys()), {"default": "black"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "run"
    CATEGORY = "lumen"

    def run(self, image, model, alpha_matting, mask_mode, bg_color="black"):
        session = _session(model)
        use_alpha = alpha_matting == "enable"
        fill = BG_COLORS.get(bg_color, (0, 0, 0))

        out_images, out_masks = [], []
        for i in range(image.shape[0]):
            arr = (image[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            pil = __import__("PIL.Image", fromlist=["Image"]).fromarray(arr, "RGB")

            cut = remove(pil, session=session, alpha_matting=use_alpha)
            alpha = np.asarray(cut.getchannel("A"), dtype=np.float32) / 255.0   # 1 = 人
            rgb = np.asarray(cut.convert("RGB"), dtype=np.float32) / 255.0

            # 透明处按底色填充（证件照就靠这个一步出底色）
            bg = np.asarray(fill, dtype=np.float32).reshape(1, 1, 3) / 255.0
            a3 = alpha[..., None]
            composed = rgb * a3 + bg * (1.0 - a3)

            mask = (1.0 - alpha) if mask_mode == "background" else alpha
            out_images.append(torch.from_numpy(composed))
            out_masks.append(torch.from_numpy(mask))

        return (torch.stack(out_images, dim=0), torch.stack(out_masks, dim=0))


NODE_CLASS_MAPPINGS = {"LumenMatte": LumenMatte}
NODE_DISPLAY_NAME_MAPPINGS = {"LumenMatte": "Lumen 抠图（rembg）"}
