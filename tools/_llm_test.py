import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = r"F:\Comfy-Desktop\ComfyUI-Shared\models\llm\models\Qwen--Qwen2.5-1.5B-Instruct\snapshots\master"

SYSTEM = (
    "You convert Chinese photo requests into English Stable Diffusion prompts. "
    'Reply with JSON only: {"positive": "...", "negative": "..."}'
)


def main() -> None:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    print(f"加载耗时 {time.time() - t0:.1f}s")

    user = "想在咖啡馆拍一张，穿白衬衫，逆光，胶片感"
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    ids = tok.apply_chat_template(
        msgs, return_tensors="pt", add_generation_prompt=True, return_dict=False
    )
    if hasattr(ids, "shape") is False:      # 旧版本会返回 dict
        ids = ids["input_ids"]

    t = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=160, do_sample=False)
    text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    print(f"生成耗时 {time.time() - t:.1f}s")
    print("输出:", text)


if __name__ == "__main__":
    main()
