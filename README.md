# lumen · AI 图像处理工作流引擎

> 上传一张照片，选功能、调参数，系统按 **ComfyUI 工作流**出图；
> 每次任务都有耗时、失败原因和可回看的 trace。
> **加一个功能 = 加一份 manifest，不改代码。**

![web](docs/img/web.png)

---

## 它是什么

一个**单机可部署的 AI 修图后端 + 极简前端**：把 ComfyUI 的工作流包成"可用的产品"——
有参数契约、有队列、有失败归因、有版本化的能力清单。

| 层 | 内容 |
|---|---|
| 前端 | 单页 HTML：工作流下拉、参数面板（从 manifest 自动生成）、结果对比、历史 |
| API | FastAPI：`/api/workflows` `/api/jobs` `/api/jobs/{id}` `/api/jobs/{id}/files/{name}` |
| 引擎 | manifest 注册 · 参数校验 · ComfyUI 客户端 · 队列 worker · SQLite 存储 · trace |
| 执行 | 本地 ComfyUI（CPU / GPU 均可），模型放共享目录 |

---

## 三个功能（同一套引擎，三份 manifest）

| 工作流 | 输入 | 关键技术 | 实测（CPU） |
|---|---|---|---|
| `portrait-retouch` 人像精修 | 人像 + 强度 | img2img（denoise 0.35~0.5） | 60s / 8 步 |
| `portrait-inpaint` 局部重绘 | 人像 + 遮罩 | VAEEncodeForInpaint（denoise **1.0**）+ 遮罩羽化 | 135s / 16 步 |
| `background-swap` 换背景 | 人像 + 背景遮罩 | 背景遮罩重绘 + 场景提示词 | 见下方指标 |

> 换背景与局部重绘**共用同一张工作流图**，只是 manifest 参数和提示词不同——
> 这是"工作流即数据"的直接证据。

---

## 快速开始

```bash
# 1) 依赖
python -m venv .venv && .venv\Scripts\activate
pip install typer rich pydantic pyyaml jinja2 httpx numpy pillow imageio-ffmpeg fastapi uvicorn

# 2) 启动本地 ComfyUI（任意 8188 端口的实现）
#    模型放到 ComfyUI 的 checkpoints 目录，manifest 里 requires.models 指向它

# 3) 跑一条
python -m lumen list
python -m lumen run --workflow portrait-retouch --image out/_in/portrait.jpg --param denoise=0.4

# 4) 起服务 + 打开 http://127.0.0.1:8077
python -m lumen serve --port 8077
```

---

## 设计要点

### 1. 工作流即数据（manifest）

```yaml
id: background-swap
version: 0.3.0
requires: { models: [sd15/sd-v1-5-inpainting.ckpt], mask: true }
params:
  scene:   { type: enum, values: [studio, beach, street, forest, office], default: beach }
  denoise: { type: float, min: 0.8, max: 1.0, default: 1.0, hint: 换背景必须 1.0 }
graph: graphs/portrait_inpaint.v0.2.0.json
```

带来三件事：**前端参数面板自动生成**、**参数在入队前校验（不烧 GPU）**、**工作流可版本化回滚**。

### 2. 按 `class_type` + 标题打补丁，不认节点 id

ComfyUI 里连出来的图，节点 id 是随机的（`1,4,7,8,9,10,14`）。所以引擎只认两件事：
节点类型，以及 `_meta.title`（比如 `positive` / `negative`）。

### 3. 失败可归因（trace）

每个作业落一份 trace：阶段耗时、模型名、错误类别（`backend_down` / `timeout` / `model_missing` / `config_error`）。
线上排查先看这个字段，再谈复现。

### 4. 参数校验挡在 GPU 之前

`denoise=0.9`（超出 manifest 的 `max: 0.7`）会直接 400，任务不会进队列——
一条跑 60 秒的失败任务，比一次 400 贵得多。

---

## 目录

```
lumen/
├── lumen/
│   ├── engine/     registry（manifest 加载）· schema（参数校验）· runner（打补丁+执行+trace）· comfy_client
│   ├── api/        store（SQLite）· worker（队列）· app（FastAPI）
│   ├── workflows/  三份 manifest
│   └── web/        单页前端
├── graphs/         ComfyUI API 格式工作流（从界面导出）
├── tools/          make_mask（遮罩图）· auto_background_mask（背景色抠图）· read_png_workflow（从出图反查工作流）
└── out/            运行产物（gitignore）
```

---

## 指标（待补实测数据）

| 指标 | 人像精修 | 局部重绘 | 换背景 |
|---|---|---|---|
| 单张耗时（CPU，536²，16 步） | 60s（8 步） | 135s | 待填 |
| 首轮可用率 | 待标定 | 待标定 | 待标定 |
| 失败分类分布 | 待统计 | 待统计 | 待统计 |

> 填法：`python -m lumen run ...` 多跑几次，把 `out/_out/*/trace.json` 里的 `stages[].ms` 汇总。

---

## 已知边界（面试时要主动说）

1. **换背景的遮罩是"背景色距离"算的**，只适合纯色/渐变背景（棚拍、证件照）；复杂背景需要分割模型（rembg / SAM）。
2. **没有 inpainting 专用模型时，局部重绘会出色块**——参数对、模型不对，一样不行。
3. 本地是 CPU，SDXL/Flux 跑不动；大模型走云端，引擎不变。
4. 单机单 worker，不是高可用；要上生产需换 Postgres + 多 worker + 对象存储。

---

## Roadmap

- [x] M1 manifest + 校验 + runner + trace + CLI
- [x] M2 HTTP API + Web 页面 + 局部重绘
- [x] M2.5 换背景（第三功能）
- [ ] M3 模型路由（SD1.5 / SDXL / Flux）+ A/B 评测台
- [ ] M4 LoRA 训练接入 + Docker + 3 分钟演示视频
