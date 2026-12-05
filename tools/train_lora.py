"""极简 SD1.5 LoRA 训练脚本（不依赖 kohya / GitHub，只用 pip 包）。

为什么自己写：
- kohya 的 sd-scripts 只能从 GitHub 拿，这台机器上所有镜像都只有 20 KB/s；
- 我们只需要一个能力：25 张图、rank 16、1000 步的**风格 LoRA**，
  用 diffusers + peft 100 多行就能做完，而且导出成 **kohya 格式**，
  ComfyUI 的 LoraLoader 可以直接加载。

依赖：torch diffusers peft transformers accelerate safetensors torchvision

用法（云端 A10）：
    python train_lora.py \
      --ckpt /mnt/workspace/v1-5-pruned-emaonly.safetensors \
      --images /mnt/workspace/train/images \
      --out /mnt/workspace/out/fashion_style_v1.safetensors \
      --steps 1000 --rank 16 --alpha 8 --lr 1e-4

先跑 3 步验证通路：
    ... --steps 3 --smoke
"""

from __future__ import annotations

import argparse
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- 数据


def load_items(images_dir: Path, size: int, device, vae, text_encoder, tokenizer,
               dtype) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """读图 + caption，预编码成 latent 和文本嵌入（省显存、提速）。"""
    paths = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    if not paths:
        raise SystemExit(f"目录里没有图片：{images_dir}")

    tf = transforms.ToTensor()
    items: list[tuple[torch.Tensor, torch.Tensor]] = []
    for idx, path in enumerate(paths, 1):
        cap_path = path.with_suffix(".txt")
        caption = cap_path.read_text(encoding="utf-8").strip() if cap_path.exists() else ""

        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            scale = size / min(w, h)
            im = im.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.LANCZOS)
            if im.width > size:
                x = random.randint(0, im.width - size)
            else:
                x = 0
            if im.height > size:
                y = random.randint(0, im.height - size)
            else:
                y = 0
            im = im.crop((x, y, x + size, y + size))
            tensor = (tf(im) * 2.0 - 1.0).unsqueeze(0).to(device=device, dtype=dtype)

        with torch.no_grad():
            latents = vae.encode(tensor).latent_dist.sample() * vae.config.scaling_factor
            tokens = tokenizer(
                caption, padding="max_length", max_length=tokenizer.model_max_length,
                truncation=True, return_tensors="pt",
            ).input_ids.to(device)
            embeds = text_encoder(tokens)[0]

        items.append((latents.cpu(), embeds.cpu()))
        log(f"  [{idx}/{len(paths)}] {path.name}  caption={caption[:48]!r}")

    return items


# ---------------------------------------------------------------- 导出 kohya 格式


_KOHYA_SUFFIX = {"lora_A": "lora_down", "lora_B": "lora_up"}


def to_kohya_state_dict(peft_state: dict, alpha: float) -> dict:
    """把 peft 的 lora_A/lora_B 转成 kohya 命名（ComfyUI 认这个）。

    peft:  base_model.model.down_blocks.0.attentions.0...to_q.lora_A.default.weight
    kohya: lora_unet_down_blocks_0_attentions_0...to_q.lora_down.weight
    """
    out: dict[str, torch.Tensor] = {}
    for key, value in peft_state.items():
        if "lora_A" in key:
            kind = "lora_A"
        elif "lora_B" in key:
            kind = "lora_B"
        else:
            continue
        name = key
        name = re.sub(r"\.lora_[AB](\.\w+)?\.weight$", "", name)
        name = name.replace("base_model.model.", "", 1)
        if name.startswith("unet."):
            name = name[len("unet."):]
        kohya_key = "lora_unet_" + name.replace(".", "_")
        out[f"{kohya_key}.{_KOHYA_SUFFIX[kind]}.weight"] = value.contiguous()
        out[f"{kohya_key}.alpha"] = torch.tensor(float(alpha))
    return out


# ---------------------------------------------------------------- 主流程


def main() -> int:
    p = argparse.ArgumentParser(description="SD1.5 LoRA 训练（diffusers + peft）")
    p.add_argument("--ckpt", required=True, help="单文件底座 .safetensors")
    p.add_argument("--images", required=True, help="图片目录（png + 同名 txt）")
    p.add_argument("--out", required=True, help="输出 .safetensors")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="只跑几步验证通路")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    log(f"device={device} dtype={dtype} steps={args.steps} rank={args.rank}")

    from diffusers import DDPMScheduler, StableDiffusionPipeline
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict

    log("加载底座 …")
    pipe = StableDiffusionPipeline.from_single_file(
        args.ckpt, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False,
    )
    unet, vae, text_encoder, tokenizer = pipe.unet, pipe.vae, pipe.text_encoder, pipe.tokenizer
    for module in (unet, vae, text_encoder):
        module.requires_grad_(False)
    unet.to(device)
    vae.to(device)
    text_encoder.to(device)

    log("注入 LoRA …")
    unet = get_peft_model(unet, LoraConfig(
        r=args.rank, lora_alpha=args.alpha,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        init_lora_weights="gaussian",
    ))
    unet.train()
    trainable = [q for q in unet.parameters() if q.requires_grad]
    n_params = sum(q.numel() for q in trainable)
    log(f"可训练参数: {n_params/1e6:.2f}M")

    log("预编码数据（latent + 文本嵌入）…")
    items = load_items(Path(args.images), args.size, device, vae, text_encoder, tokenizer, dtype)
    log(f"数据: {len(items)} 条")

    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=args.lr * 0.1)

    def save(path: Path) -> None:
        from safetensors.torch import save_file

        sd = to_kohya_state_dict(get_peft_model_state_dict(unet), args.alpha)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(sd, str(path), metadata={
            "ss_network_module": "networks.lora",
            "ss_network_dim": str(args.rank),
            "ss_network_alpha": str(args.alpha),
            "ss_base_model": "sd15",
            "ss_training_steps": str(args.steps),
            "ss_resolution": str(args.size),
        })
        log(f"已保存 {path}（{len(sd)} 个张量）")

    started = time.time()
    for step in range(1, args.steps + 1):
        latents, embeds = random.choice(items)
        latents = latents.to(device=device, dtype=dtype)
        embeds = embeds.to(device=device, dtype=dtype)

        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device
        ).long()
        noisy = noise_scheduler.add_noise(latents, noise, timesteps)

        pred = unet(noisy, timesteps, encoder_hidden_states=embeds).sample
        loss = F.mse_loss(pred.float(), noise.float())

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if step % 10 == 0 or step == 1:
            elapsed = time.time() - started
            speed = step / max(elapsed, 1e-6)
            eta = (args.steps - step) / max(speed, 1e-6)
            log(f"step {step}/{args.steps}  loss={loss.item():.4f}  "
                f"lr={scheduler.get_last_lr()[0]:.2e}  {speed:.2f}it/s  ETA {eta/60:.1f}min")

        if args.save_every and step % args.save_every == 0 and step != args.steps:
            save(Path(args.out).with_name(f"{Path(args.out).stem}-{step:06d}.safetensors"))

    save(Path(args.out))
    log(f"完成，用时 {(time.time()-started)/60:.1f} 分钟")
    if args.smoke:
        log("（smoke 模式：只验证通路，权重无意义）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
