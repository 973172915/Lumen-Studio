# 时尚写真 LoRA 训练集

- 风格簇：0（从 36 张里取最一致的 28 张）
- 训练分辨率：短边 512（宽高取 8 的倍数）
- 触发词：`lumensty`
- train **25** / val **3**（val 只用于训练后对比，不进训练集）

## 目录

```
train/
├── images/   train 图 + 同名 .txt caption
├── val/      val 图 + 同名 .txt（训练后对比用）
└── dataset.toml
```

## 训练命令（云端 4090，约 20~40 分钟）

```bash
accelerate launch --num_cpu_threads_per_process 8 train_network.py \
  --config_file /root/train/dataset.toml \
  --pretrained_model_name_or_path /root/models/v1-5-pruned-emaonly.safetensors \
  --output_dir /root/out --output_name fashion_style_v1 \
  --network_module networks.lora --network_dim 16 --network_alpha 8 \
  --learning_rate 1e-4 --max_train_steps 1000 \
  --save_every_n_steps 250 --mixed_precision fp16 --save_model_as safetensors \
  --optimizer_type AdamW8bit --lr_scheduler cosine --lr_warmup_steps 50
```
