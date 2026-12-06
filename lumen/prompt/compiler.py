"""提示词编译：把用户的中文需求改写成 SD 能吃的 positive / negative。

为什么需要：
- 用户只会说"想在咖啡馆拍，白衬衫，逆光，胶片感"；
- SD 只认"逗号分隔的英文关键词"，而且"逆光"必须写成 backlit 而不是 inverted light。

设计要点：
1. **强制 JSON 输出**，解析失败则把原文当关键词兜底；
2. **负向词兜底**：模型没给就合并默认负面词表；
3. **模型懒加载 + 进程内缓存**：一次加载 3 秒，之后每次只花 5~10 秒；
4. **可选降级**：模型缺失时抛 PromptCompileError，调用方回退到预设提示词。
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

DEFAULT_NEGATIVE = (
    "cropped head, out of frame, blurry, deformed, extra limbs, extra fingers, "
    "text, watermark, low quality, plastic skin"
)

SYSTEM_PROMPT = """你是 Stable Diffusion 提示词工程师。把用户的中文拍摄需求改写成英文 SD1.5 提示词。

规则：
1. positive 用逗号分隔的英文关键词，不要完整句子、不要句号
2. 必须覆盖：主体、镜头/构图、服装、场景、光线、色调与质感
3. 摄影术语要准确：逆光=backlit，侧光=side light，柔光=soft light，浅景深=shallow depth of field
4. negative 只写要避免的缺陷，不要重复 positive
5. 只使用常见的摄影/时尚英文词汇，不要自造复合词、不要翻译腔
6. 只输出 JSON，不要任何解释

示例：
用户：想在海边拍，穿白裙子，傍晚，逆光，有氛围感
{"positive": "fashion editorial photo, woman, full body, white flowing dress, beach, sunset, backlit, rim light, warm tones, cinematic, film grain", "negative": "cropped head, blurry, deformed, extra limbs, text, watermark, low quality"}

用户：室内咖啡馆，白衬衫，窗边，柔和光线，干净
{"positive": "portrait photo, woman, upper body, white shirt, cafe interior, sitting by window, soft daylight, clean background, natural skin texture, shallow depth of field", "negative": "blurry, plastic skin, deformed hands, text, watermark"}
"""

_MODELS: dict[str, tuple] = {}


class PromptCompileError(RuntimeError):
    """改写成败（模型缺失、超时、输出不可解析）。"""


def _load(model_dir: str | Path):
    key = str(model_dir)
    if key in _MODELS:
        return _MODELS[key]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(model_dir)
    if not path.exists():
        raise PromptCompileError(f"提示词模型不存在：{path}")

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.float32)
    model.eval()
    _MODELS[key] = (tok, model)
    print(f"[prompt] 模型加载完成 {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
    return tok, model


def _extract_json(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def rewrite(
    user_text: str,
    *,
    model_dir: str | Path,
    max_new_tokens: int = 220,
    timeout_s: float = 180.0,
    fallback_negative: str = DEFAULT_NEGATIVE,
) -> dict:
    """中文需求 -> {"positive", "negative", "raw", "seconds", "degraded"}。"""
    user_text = (user_text or "").strip()
    if not user_text:
        raise PromptCompileError("用户提示词为空")

    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise PromptCompileError(f"缺少 torch：{exc}") from exc

    tok, model = _load(model_dir)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    ids = tok.apply_chat_template(
        messages, return_tensors="pt", add_generation_prompt=True, return_dict=False
    )
    if not hasattr(ids, "shape"):
        ids = ids["input_ids"]

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    seconds = time.time() - t0
    raw = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

    data = _extract_json(raw)
    degraded = False
    if data is None:
        # 解析失败：把原文当关键词用，至少不崩
        positive = re.sub(r"\s+", " ", user_text)
        negative = fallback_negative
        degraded = True
    else:
        positive = str(data.get("positive") or "").strip().rstrip(".")
        negative = str(data.get("negative") or "").strip().rstrip(".")
        if not positive:
            positive = re.sub(r"\s+", " ", user_text)
            degraded = True
        if not negative:
            negative = fallback_negative

    return {
        "positive": positive,
        "negative": negative,
        "raw": raw,
        "seconds": round(seconds, 2),
        "degraded": degraded,
    }


def main() -> int:
    import argparse

    p = argparse.ArgumentParser(description="中文需求 -> SD positive/negative")
    p.add_argument("text")
    p.add_argument(
        "--model",
        default=r"F:\Comfy-Desktop\ComfyUI-Shared\models\llm\models\Qwen--Qwen2.5-1.5B-Instruct\snapshots\master",
    )
    p.add_argument("--json", action="store_true", help="只输出一行 JSON（供子进程调用）")
    p.add_argument("--max-new-tokens", type=int, default=220)
    args = p.parse_args()

    result = rewrite(args.text, model_dir=args.model, max_new_tokens=args.max_new_tokens)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
