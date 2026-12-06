# 一寸光影 · Inchlight Studio

> **一次性说清**：把 ComfyUI 的工作流包成"能交付的产品"——
> 上传一张照片，选场景、调参数，出片；每次任务都有耗时、失败原因和可追溯的 trace。
> **加一个功能 = 加一份 manifest，不改代码。**

<p align="center">
  <img src="docs/img/idphoto.jpg" width="150" alt="证件照">
  <img src="docs/img/sheet_one_inch_blue.jpg" width="270" alt="相纸排版">
  <img src="docs/img/fashion.png" width="240" alt="时尚写真">
</p>

> 左：一寸证件照（295×413 @300dpi）· 中：6 寸相纸排版 · 右：时尚写真（自训 LoRA + 自动换脸）

---

## 能做什么

| 工作流 | 输入 | 输出 | 实测耗时（CPU） | 状态 |
|---|---|---|---|---|
| **证件照** `idphoto` | 一张照片 | 白/蓝/红/灰底，一寸/二寸，300dpi + 6 条合规报告 | **6 秒** | ✅ |
| **证件照（西装）** `idphoto-suit` | 一张照片 | 同上 + 自动补肩 + 换西装 | **80 秒** | ✅ |
| **人像精修** `portrait-retouch` | 照片 + 强度 | 磨皮/通透，结构不变 | **60 秒** | ✅ |
| **局部重绘** `portrait-inpaint` | 照片 + 遮罩 | 只改遮罩区域 | **135 秒** | ✅ |
| **换背景** `background-swap` | 照片 + 场景 | 自动抠图 + 背景重绘 | **145 秒** | ✅ |
| **时尚写真** `fashion-portrait` | 照片 + 中文描述 | 新姿势/穿搭/场景 + **保脸** + 高清修复 | **160~420 秒** | ✅ |

**三件别人不常做、这里做了的事：**

1. **合规校验可量化** —— 证件照不是"看着行"，是 6 条规则打分（背景覆盖率 / 人脸占比 / 头顶留白 / 清晰度 / 无阴影 / 人物反差），不合格直接说原因
2. **身份可量化** —— 换脸后自动算 insightface 余弦相似度，达标线 0.5，实测 **0.825**
3. **提示词可编译** —— 用户说中文（"想在咖啡馆拍，白衬衫，逆光，胶片感"），本地 Qwen2.5-1.5B 改写成 SD 提示词（`逆光 → backlit`）

---

## 架构

```
┌──────────────────────────────────────────────────────────────┐
│ Web（单页）  上传 → 选场景 → 参数面板（manifest 自动生成）→ 结果 + 报告 │
├──────────────────────────────────────────────────────────────┤
│ API  FastAPI   /api/workflows /api/jobs /api/upload /files    │
├──────────────────────────────────────────────────────────────┤
│ 引擎  manifest 注册 · 参数契约 · 队列 worker · SQLite · trace    │
│       ├─ preflight   准入检查（人脸/数量/占比）                  │
│       ├─ preprocess  自动生成遮罩（换装区域）                    │
│       ├─ prompt      中文 → 正/负向提示词（本地 LLM + 子进程桥接） │
│       ├─ postprocess 规格裁剪 / 合规校验 / 换脸 / 修复 / 重试     │
│       └─ spec+compliance  证件照几何与规则（纯函数，可单测）      │
├──────────────────────────────────────────────────────────────┤
│ 执行  ComfyUI（像素生成） + insightface/inswapper（换脸）        │
│       + GFPGAN（修复） + Qwen2.5-1.5B（提示词）                 │
└──────────────────────────────────────────────────────────────┘
```

---

## 三个关键设计

### 1. 工作流即数据（manifest）

```yaml
id: fashion-portrait
version: 0.2.0
params:
  prompt_text: { type: text, default: "" }
  seed:        { type: int, min: -1, default: -1 }   # -1 = 每次随机
  preset:      { type: enum, values: [street_leaning, studio_halfbody, ...] }
  style_strength: { type: float, min: 0.4, max: 1.0, default: 0.7 }
prompt:
  compile: llm
  model: <本地 Qwen 路径>
postprocess:
  type: faceswap
  retries: 2          # 生成的图没脸 → 自动换 seed 重画
```

带来三件事：**前端参数面板自动生成**、**参数在入队前校验**、**功能可版本化回滚**。

### 2. 参数与准入挡在 GPU 之前

- 参数越界 / 未知参数 → **400**，不进队列
- 照片不合格（没脸 / 多脸 / 脸太小）→ **0.7 秒拒绝**，并说清原因
- 一次证件照 6 秒、写真 4 分钟，**白跑一次很贵**

### 3. 失败可归因（trace）

每个作业落一份 trace：阶段耗时、实际 seed、使用的模型、编译后的提示词、错误类别
（`backend_down` / `timeout` / `model_missing` / `input_rejected` / `config_error`）。

---

## 实验与数据（写进简历的那种）

### LoRA 消融：同 prompt 同 seed，只换训练步数

<p align="center"><img src="docs/img/lora_ablation.jpg" width="520" alt="LoRA 消融"></p>

| 版本 | 结果 |
|---|---|
| 无 LoRA | 彩色街拍，普通 |
| 250 步 | 有杂志感，仍彩色 |
| **500 步** | ✅ 最佳：高对比黑白时装，人物完整 |
| 1000 步 | 风格最强但**构图失控**（人只剩腿）→ 轻度过拟合 |

### 参数对比：保脸 vs 上风格

<p align="center"><img src="docs/img/param_compare.jpg" width="640" alt="参数对比"></p>

| denoise / 风格强度 | 身份保持 | 风格 |
|---|---|---|
| 0.35 / 0.5 | 几乎不变 | 太弱（像精修） |
| **0.45 / 0.6** | ✅ 能认出 | 中等（推荐） |
| 0.55 / 0.75 | ⚠️ 下巴变柔、偏雌化 | 强但漂移 |

### 训练与成本

| 项 | 数值 |
|---|---|
| 数据 | 96 张 → 去重/质量过滤后 84 张 → 风格聚类取 28 张 |
| 训练 | SD1.5 LoRA，rank 16 / alpha 8 / 1000 步 / batch 2 / 512 |
| 耗时 | **5 分 46 秒**（A10，2.89 it/s） |
| 成本 | **约 ¥0.2** |
| loss | 0.154 → 0.13 |
| 换脸身份相似度 | **0.825**（达标线 0.5） |

---

## 模型发布

| 模型 | 说明 | 链接 |
|---|---|---|
| **Inchlight Fashion LoRA** | SD1.5 高对比时装风格 · rank 16 / 500 步 / 触发词 `lumensty` · 26 MB | [ModelScope](https://www.modelscope.cn/models/q973172915/inchlight-fashion-lora) |

> 训练细节、消融数据、ComfyUI/diffusers 用法、许可与局限都写在模型卡里。
> 已公开，可直接下载：ashion_style_v1.safetensors（26 MB）

---

## 快速开始

### 需要自己下载的东西（本仓库不含）

| 模型 | 大小 | 用途 |
|---|---|---|
| `sd15/v1-5-pruned-emaonly.safetensors` | 3.97 GB | 生成底模 |
| `sd15/sd-v1-5-inpainting.ckpt` | 3.97 GB | 局部重绘 / 换背景 |
| `inswapper_128.onnx` | 529 MB | 换脸（**非商用**） |
| insightface `buffalo_l` | 275 MB | 人脸检测/识别 |
| `GFPGANv1.4.pth` | 348 MB | 人脸修复 |
| Qwen2.5-1.5B-Instruct | 3.0 GB | 中文提示词改写 |
| 自训 LoRA `fashion_style_v1` | 26 MB | 时尚写真风格（[ModelScope](https://www.modelscope.cn/models/q973172915/inchlight-fashion-lora)） |

### 需要在本机改的路径

`lumen/workflows/*.yaml` 里有两处绝对路径，换成你机器上的：

```yaml
prompt:
  python: <ComfyUI 的 python.exe>      # 用于子进程调用 LLM
  model:  <Qwen2.5-1.5B-Instruct 目录>
postprocess:
  python: <ComfyUI 的 python.exe>      # 用于子进程换脸
```

### 启动

```powershell
# 1) 先起 ComfyUI（默认 8188）
# 2) 再起本服务
python -m lumen serve --port 8077
# 3) 浏览器打开 http://127.0.0.1:8077/
```

Windows 有一键脚本：`启动 Web.bat` / `停止 Web.bat`。

```bash
# 命令行也能跑
python -m lumen list
python -m lumen run --workflow idphoto --image out/_in/portrait.png --param size=one_inch --param bg=blue
```

---

## 目录

```
lumen/
├── lumen/
│   ├── engine/     registry(manifest) · schema(参数校验) · runner · comfy_client
│   ├── api/        store(SQLite) · worker(队列) · app(FastAPI)
│   ├── spec/       证件照几何 · 合规校验入口 · 换装遮罩 · 预处理 · 后处理
│   ├── compliance/ 6 条可量化规则
│   ├── prompt/     提示词编译（Qwen）+ 跨解释器桥接
│   ├── data/       数据集清洗 · pHash 去重 · 风格聚类
│   ├── workflows/  6 份 manifest
│   └── web/        单页前端
├── graphs/         ComfyUI API 格式工作流
├── configs/        证件照规格 · 写真姿势预设
├── custom_nodes/   自研 ComfyUI 节点（抠图 / 证件照出片）
├── tools/          遮罩 · 数据集清洗 · 训练集构建 · 换脸 · 消融对比 · 相似度
└── tests/          单元测试（几何 / 合规 / 准入 / 数据管线）
```

---

## 已知边界（面试要主动说）

1. **换脸模型 `inswapper_128` 明确禁止商用** —— 演示可以，产品化必须换方案（IPAdapter FaceID / 商采）
2. **侧脸、小脸换不好** —— inswapper 只在 128×128 上做替换，脸 < 96px 或大侧脸会糊
3. **本地是 CPU** —— 写真 512×768 约 4~7 分钟；SDXL/Flux 必须上云
4. **写真 LoRA 绑定了"年轻女性时装"** —— 因为训练集单一；男性输入会漂移（实测过）
5. **单机单 worker** —— 不是高可用架构，上生产要换 Postgres + 多 worker + 对象存储

---

## Roadmap

- [x] M1 manifest + 参数契约 + runner + trace + CLI
- [x] M2 HTTP API + Web + 局部重绘 + 换背景
- [x] M3 证件照（合规校验 + 换西装）+ 自研 ComfyUI 节点
- [x] M4 时尚写真（数据清洗 → LoRA 训练 → 消融/参数评测 → 自动换脸）
- [x] M5 中文提示词编译（本地 LLM）
- [ ] M6 分区磨皮（人像美化 v0.4）+ 4 项美化指标
- [ ] M7 TTS + 成片（一图一文 → 竖屏短片）
- [ ] M8 Docker 部署 + 3 分钟演示视频

---

## 许可

代码 MIT。**第三方模型（inswapper / insightface / SD1.5 / GFPGAN / Qwen）各有许可限制**，
详见 [LICENSE](LICENSE) 末尾的说明。本项目为作品集与技术验证用途，不构成可商用交付。
