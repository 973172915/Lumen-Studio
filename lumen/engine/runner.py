"""跑一条任务：参数校验 -> 上传 -> 打补丁 -> 执行 -> 下载 -> trace。"""

from __future__ import annotations

import json
import random
import subprocess
import time

import yaml
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..errors import InputRejected
from .comfy_client import ComfyClient
from .schema import resolve

POSITIVE = (
    "professional portrait photo, natural skin texture, soft daylight, 85mm lens, "
    "sharp eyes, clean background, style:{style}"
)
INPAINT_POSITIVE = "black fabric, dark shadow, seamless texture, photographic"
NEGATIVE = "blurry, deformed face, extra fingers, watermark, text, plastic skin, over-smoothed"
INPAINT_NEGATIVE = "text, watermark, logo, letters, white, gray, blank, flat, patch, uniform"

# 换背景：场景 -> 背景提示词（提示词要"具体名词"，抽象词会出色块）
SCENE_PROMPTS: dict[str, str] = {
    "studio": "clean light-gray studio backdrop, soft gradient sweep, even lighting, no objects",
    "white": "clean pure white studio background, soft shadow under chin, even lighting, no objects",
    "beach": "sunny beach background, ocean horizon, soft warm light, shallow depth of field",
    "street": "blurred city street at dusk, warm bokeh lights, urban background, shallow depth of field",
    "forest": "green forest background, dappled sunlight, soft bokeh leaves",
    "office": "modern office background, glass and wood, warm light, blurred",
}
BACKGROUND_NEGATIVE = (
    "person, face, portrait, text, watermark, logo, seam, halo, border, frame, flat color, uniform"
)

# 换西装：正向要写清"西装 + 衬衫 + 领带"，负向要挡住休闲服
SUIT_POSITIVE = (
    "dark navy business suit, white dress shirt, silk tie, formal business attire, "
    "studio lighting, sharp fabric texture, tailored shoulders"
)
SUIT_NEGATIVE = (
    "casual clothes, t-shirt, hoodie, sweater, bare shoulders, text, watermark, "
    "deformed collar, distorted neckline, blurry, extra fingers"
)


@dataclass
class Trace:
    """一次任务的执行记录：这是"失败可归因"的最小载体。"""

    job_id: str
    workflow: str
    params: dict
    seed: int
    mask: str | None = None
    stages: list = field(default_factory=list)
    artifacts: dict = field(default_factory=dict)
    outcome: str = "running"
    error_class: str | None = None
    error: str | None = None

    def stage(self, name: str, ms: float, **extra) -> None:
        self.stages.append({"name": name, "ms": round(ms, 1), **extra})

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def _find(graph: dict, class_type: str) -> str | None:
    for nid, node in graph.items():
        if node.get("class_type") == class_type:
            return nid
    return None


def _by_title(graph: dict, title: str) -> str:
    for nid, node in graph.items():
        if (node.get("_meta") or {}).get("title") == title:
            return nid
    raise ValueError(f"图里没有标题为 {title!r} 的节点（右键改标题）")


def patch_graph(
    graph: dict,
    *,
    image_name: str,
    ckpt: str | None = None,
    positive: str | None = None,
    negative: str | None = None,
    seed: int | None = None,
    steps: int | None = None,
    cfg: float | None = None,
    denoise: float | None = None,
    mask_name: str | None = None,
    grow_mask: int | None = None,
    matte_bg: str | None = None,
    lora_strength: float | None = None,
) -> str:
    """按 class_type / 标题打补丁，返回 SaveImage 的节点 id。

    图里没有哪类节点就跳过哪类补丁——所以同一个引擎既能跑
    "生图工作流"（有 KSampler），也能跑"纯图像处理工作流"（如证件照，没有采样器）。
    """
    src_node = _find(graph, "LoadImage")
    if src_node is not None:          # text2img 图没有 LoadImage，跳过
        graph[src_node]["inputs"]["image"] = image_name

    if ckpt:
        ckpt_node = _find(graph, "CheckpointLoaderSimple")
        if ckpt_node is not None:
            graph[ckpt_node]["inputs"]["ckpt_name"] = ckpt

    if positive is not None and negative is not None:
        try:
            graph[_by_title(graph, "positive")]["inputs"]["text"] = positive
            graph[_by_title(graph, "negative")]["inputs"]["text"] = negative
        except ValueError:
            pass  # 图里没有提示词节点（如证件照），跳过

    ks_node = _find(graph, "KSampler")
    if ks_node is not None:
        updates = {}
        if seed is not None:
            updates["seed"] = seed
        if steps is not None:
            updates["steps"] = steps
        if cfg is not None:
            updates["cfg"] = cfg
        if denoise is not None:
            updates["denoise"] = denoise
        graph[ks_node]["inputs"].update(updates)

    if mask_name:
        mask_node = _find(graph, "LoadImageMask")
        if mask_node is None:
            raise ValueError("这个工作流没有 LoadImageMask 节点，不能传遮罩")
        graph[mask_node]["inputs"]["image"] = mask_name
        graph[mask_node]["inputs"]["channel"] = "red"  # 我们约定：白=要重绘

    if grow_mask is not None:
        inpaint_node = _find(graph, "VAEEncodeForInpaint")
        if inpaint_node is not None:
            graph[inpaint_node]["inputs"]["grow_mask_by"] = grow_mask

    matte_node = _find(graph, "LumenMatte")
    if matte_node is not None and matte_bg:
        graph[matte_node]["inputs"]["bg_color"] = matte_bg

    if lora_strength is not None:
        for nid, node in graph.items():
            if node.get("class_type") == "LoraLoader":
                node["inputs"]["strength_model"] = float(lora_strength)

    out_node = _find(graph, "SaveImage")
    if out_node is None:
        raise ValueError("图里没有 SaveImage 节点")
    return out_node


def preflight(workflow, image: Path):
    """输入准入检查（有 preflight 配置的工作流才做）。"""
    cfg = workflow.preflight or {}
    if not cfg:
        return None
    if cfg.get("type") != "idphoto":
        raise ValueError(f"未知准入检查类型 {cfg.get('type')!r}")
    from ..spec.preflight import check_input

    lo, hi = cfg.get("face_ratio", [0.25, 0.65])
    return check_input(
        image,
        face_ratio=(float(lo), float(hi)),
        max_faces=int(cfg.get("max_faces", 1)),
        min_face_px=int(cfg.get("min_face_px", 60)),
    )


def _classify(exc: Exception) -> str:
    """把异常归到一个可统计的类别里——线上排查全靠这个字段。"""
    msg = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, InputRejected):
        return "input_rejected"
    if isinstance(exc, FileNotFoundError):
        return "config_error"
    if "Unavailable" in msg or "不可用" in msg:
        return "backend_down"
    if any(k in msg for k in ("无法连接", "10061", "ConnectError", "Connection refused", "ConnectionError")):
        return "backend_down"
    if "超时" in msg or "timeout" in msg.lower():
        return "timeout"
    if "ckpt" in msg or "模型" in msg:
        return "model_missing"
    return "backend_error"


def _preprocess(workflow, image_path: Path, params: dict) -> Path | None:
    """跑图之前需要自动生成的输入（例如换装的衣服遮罩）。"""
    kind = (workflow.preprocess or {}).get("type")
    if not kind:
        return None
    if kind == "suit_mask":
        from PIL import Image

        from ..spec.clothes import suit_mask_for_crop
        from ..spec.geometry import detect_head_bbox, load_spec, plan_crop

        config = workflow.preprocess.get("config", "configs/idphoto.yaml")
        spec = load_spec(config)
        size = spec.size(str(params.get("size", "one_inch")))
        with Image.open(image_path) as im:
            img = im.convert("RGB")
            head, _ = detect_head_bbox(img)
            plan = plan_crop(
                img.size, head, (size.w, size.h),
                face_ratio=spec.composition.face_ratio,
                head_margin=spec.composition.head_margin,
            )
            mask = suit_mask_for_crop(
                img.size, plan,
                top_ratio=float(workflow.preprocess.get("top_ratio", 0.56)),
            )
        dest = image_path.with_name(f"suitmask_{image_path.stem}.png")
        mask.save(dest)
        return dest
    raise ValueError(f"未知预处理类型 {kind!r}")


def _faceswap(workflow, dest: Path, source_image: Path) -> dict:
    """调 ComfyUI 环境里的 python 跑换脸（insightface + inswapper + GFPGAN）。"""
    cfg = workflow.postprocess or {}
    py = cfg.get("python")
    if not py or not Path(str(py)).exists():
        raise FileNotFoundError(f"faceswap 需要 ComfyUI 的 python，当前配置：{py}")
    script = Path(cfg.get("script", "tools/faceswap.py"))
    if not script.is_absolute():
        script = Path.cwd() / script

    out = dest.with_name(f"{dest.stem}_faceswap.png")
    cmd = [str(py), str(script), "--source", str(source_image), "--target", str(dest), "--out", str(out)]
    if cfg.get("gfpgan", True):
        cmd.append("--gfpgan")
    if cfg.get("gfpgan_weight") is not None:
        cmd += ["--gfpgan-weight", str(cfg["gfpgan_weight"])]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0 or not out.exists():
        tail = (proc.stderr or proc.stdout or "")[-600:]
        raise RuntimeError(f"faceswap 失败：{tail}")
    return {"faceswap": str(out)}


def _postprocess(workflow, dest: Path, params: dict, client=None, source_image: Path | None = None) -> dict:
    """工作流跑完后的"规格化"阶段：裁剪、排版、合规校验，必要时再调一次 ComfyUI 补身。"""
    kind = (workflow.postprocess or {}).get("type")
    if not kind:
        return {}
    if kind == "faceswap":
        if source_image is None:
            raise ValueError("faceswap 需要原始输入图（提供脸）")
        return _faceswap(workflow, dest, source_image)

    if kind == "idphoto":
        from ..spec.postprocess import run_idphoto

        return run_idphoto(
            dest,
            config=workflow.postprocess.get("config", "configs/idphoto.yaml"),
            size=str(params.get("size", "one_inch")),
            bg=str(params.get("bg", "blue")),
        )

    if kind == "idphoto_suit":
        from PIL import Image

        from ..compliance import evaluate
        from ..spec.clothes import body_fill_mask
        from ..spec.geometry import load_spec, save_jpeg
        from ..spec.postprocess import run_idphoto

        config = workflow.postprocess.get("config", "configs/idphoto.yaml")
        size_key = str(params.get("size", "one_inch"))
        bg_key = str(params.get("bg", "blue"))

        # ① 先出合规证件照（抠图+底色已由主图完成，这里只做裁剪/排版/校验）
        base = run_idphoto(dest, config=config, size=size_key, bg=bg_key, make_sheet=True)
        jpg = Path(base["idphoto"])

        # ② 在成品画布上补肩 + 换西装（原图没有身体时必需）
        with Image.open(jpg) as im:
            mask = body_fill_mask(
                im.convert("RGB"),
                top_ratio=float(workflow.postprocess.get("top_ratio", 0.58)),
            )
        mask_path = jpg.with_name(f"{jpg.stem}_bodymask.png")
        mask.save(mask_path)

        if client is not None:
            graph = json.loads(
                Path(workflow.postprocess["fill_graph"]).read_text(encoding="utf-8")
            )
            models = workflow.requires.get("models") or []
            ckpt = client.resolve_checkpoint(models[0]) if models else None
            img_name = client.upload_image(jpg, filename=f"{jpg.stem}_src.png")
            mask_name = client.upload_image(mask_path, filename=f"{mask_path.stem}.png")
            out_node = patch_graph(
                graph,
                image_name=img_name,
                ckpt=ckpt,
                positive=SUIT_POSITIVE,
                negative=SUIT_NEGATIVE,
                seed=int(params.get("seed", 12345)),
                steps=params.get("steps"),
                cfg=params.get("cfg"),
                denoise=params.get("denoise"),
                mask_name=mask_name,
            )
            filled = jpg.with_name(f"{jpg.stem}_filled.png")
            client.run(graph, output_node=out_node, dest=filled)

            spec = load_spec(config)
            size_spec = spec.size(size_key)
            canvas = Image.open(filled).convert("RGB").resize(
                (size_spec.w, size_spec.h), Image.LANCZOS
            )  # inpaint 会裁到 8 的倍数，这里拉回规格尺寸
            report = evaluate(
                filled,
                tuple(base.get("face_out") or (0, 0, 1, 1)),
                spec.checks,
                bg_color=spec.background(bg_key),
            )
            save_jpeg(canvas, jpg, dpi=size_spec.dpi)
            base["compliance"] = report.as_dict()
            base["filled"] = str(filled)

        return base

    raise ValueError(f"未知后处理类型 {kind!r}")


def run(
    client: ComfyClient,
    workflow,
    image: Path,
    overrides: dict,
    out_dir: Path,
    seed: int = 12345,
    mask: Path | None = None,
    job_id: str | None = None,
) -> tuple[Trace, Path | None]:
    params = resolve(workflow, overrides)  # 参数不合规在这里就抛，不进 GPU

    # seed：manifest 里声明了就用它；-1 表示每次随机
    seed_param = params.get("seed")
    if seed_param is None:
        final_seed = seed
    elif int(seed_param) < 0:
        final_seed = random.randint(0, 2**31 - 1)
    else:
        final_seed = int(seed_param)
    seed = final_seed

    # 需要遮罩但没给：有些工作流能自己算（换装的西装区域）
    if mask is None and workflow.preprocess:
        mask = _preprocess(workflow, Path(image), params)

    needs_mask = bool(workflow.requires.get("mask"))
    if needs_mask and mask is None:
        raise ValueError(f"工作流 {workflow.ref} 需要遮罩（--mask）")

    trace = Trace(
        job_id=job_id or time.strftime("%Y%m%d-%H%M%S"),
        workflow=workflow.ref,
        params=params,
        seed=seed,
        mask=Path(mask).name if mask else None,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        # ① 准入检查：不合格的图在这里就停，不进 ComfyUI
        t = time.perf_counter()
        gate = preflight(workflow, Path(image))
        if gate is not None:
            trace.artifacts = {"preflight": gate.as_dict()}
            trace.stage("preflight", (time.perf_counter() - t) * 1000, passed=gate.passed)
            if not gate.passed:
                raise InputRejected(gate.reason, gate.as_dict())

        graph = json.loads(workflow.graph.read_text(encoding="utf-8"))

        t = time.perf_counter()
        # 文件名里带 job_id：避免 ComfyUI 把"同名上传"当成同一份输入而命中旧缓存
        image_name = client.upload_image(Path(image), filename=f"{trace.job_id}_{Path(image).name}")
        mask_name = (
            client.upload_image(Path(mask), filename=f"{trace.job_id}_{Path(mask).name}")
            if mask else None
        )
        trace.stage("upload", (time.perf_counter() - t) * 1000, file=Path(image).name, mask=trace.mask)

        models = workflow.requires.get("models") or []
        ckpt = client.resolve_checkpoint(models[0]) if models else None

        prompt_source = "default"
        positive = negative = None
        if "preset" in params and workflow.presets:   # 时尚写真：姿势/场景预设
            data = yaml.safe_load(Path(workflow.presets).read_text(encoding="utf-8")) or {}
            entry = (data.get("presets") or {}).get(str(params["preset"]))
            if entry is None:
                raise ValueError(f"未知预设 {params['preset']!r}")
            positive = str(entry["prompt"]).format(trigger=data.get("trigger", "lumensty"))
            negative = str(data.get("negative", NEGATIVE))
            prompt_source = "preset"
        elif "scene" in params:                    # 换背景
            positive = SCENE_PROMPTS.get(str(params["scene"]), SCENE_PROMPTS["studio"])
            negative = BACKGROUND_NEGATIVE
            prompt_source = "scene"
        elif (workflow.preprocess or {}).get("type") == "suit_mask":   # 换西装
            positive, negative = SUIT_POSITIVE, SUIT_NEGATIVE
            prompt_source = "suit"
        elif needs_mask:                           # 局部重绘
            positive, negative = INPAINT_POSITIVE, INPAINT_NEGATIVE
            prompt_source = "inpaint"
        elif "denoise" in params:                  # 人像精修
            positive = POSITIVE.format(style=params.get("style", "natural"))
            negative = NEGATIVE
            prompt_source = "retouch"

        # 用户自定义提示词：用本地 LLM 编译成 positive / negative
        user_text = str(params.get("prompt_text") or "").strip()
        if user_text and (workflow.prompt_cfg or {}).get("compile") == "llm":
            cfg = workflow.prompt_cfg
            t_compile = time.perf_counter()
            try:
                from ..prompt.compiler import rewrite as _compile_inproc
                import torch  # noqa: F401

                compiled = _compile_inproc(
                    user_text,
                    model_dir=cfg.get("model", ""),
                    max_new_tokens=int(cfg.get("max_new_tokens", 220)),
                )
            except ImportError:
                # 当前解释器没有 torch → 用子进程借 ComfyUI 的 python
                from ..prompt.bridge import compile_prompt as _compile_bridge

                compiled = _compile_bridge(
                    user_text,
                    python=cfg.get("python", ""),
                    model_dir=cfg.get("model", ""),
                    max_new_tokens=int(cfg.get("max_new_tokens", 220)),
                )
            positive = compiled["positive"]
            negative = compiled["negative"]
            prompt_source = "llm"
            trace.artifacts["prompt"] = {
                "user": user_text,
                "positive": positive,
                "negative": negative,
                "seconds": compiled.get("seconds", 0),
                "degraded": compiled.get("degraded", False),
            }
            trace.stage(
                "prompt_compile", (time.perf_counter() - t_compile) * 1000,
                llm_seconds=compiled.get("seconds", 0), degraded=compiled.get("degraded", False),
            )

        # 无论走 LLM 还是预设，都把最终提示词记进 trace，前端才能展示
        trace.artifacts.setdefault(
            "prompt",
            {
                "user": user_text,
                "positive": positive or "",
                "negative": negative or "",
                "seconds": 0,
                "degraded": False,
                "source": prompt_source,
            },
        )
        trace.artifacts["prompt"]["source"] = trace.artifacts["prompt"].get("source") or prompt_source

        retries = int((workflow.postprocess or {}).get("retries", 0) or 0)
        attempts = max(1, retries + 1)
        last_error: Exception | None = None
        extra: dict = {}
        dest = out_dir / f"{trace.job_id}.png"

        # 生成 + 后处理；后处理失败（常见：生成的图里没有脸）就换 seed 重来
        for attempt in range(attempts):
            attempt_seed = seed if attempt == 0 else random.randint(0, 2**31 - 1)
            graph = json.loads(workflow.graph.read_text(encoding="utf-8"))
            out_node = patch_graph(
                graph,
                image_name=image_name,
                ckpt=ckpt,
                positive=positive,
                negative=negative,
                seed=attempt_seed,
                steps=params.get("steps"),
                cfg=params.get("cfg"),
                denoise=params.get("denoise"),
                mask_name=mask_name,
                grow_mask=params.get("grow_mask"),
                matte_bg=params.get("bg"),
                lora_strength=params.get("style_strength"),
            )
            dest = out_dir / (
                f"{trace.job_id}.png" if attempt == 0 else f"{trace.job_id}_try{attempt + 1}.png"
            )

            t = time.perf_counter()
            client.run(graph, output_node=out_node, dest=dest)
            trace.stage(
                "generate", (time.perf_counter() - t) * 1000,
                model=ckpt or "none", attempt=attempt + 1, seed=attempt_seed,
            )

            t = time.perf_counter()
            try:
                extra = _postprocess(workflow, dest, params, client, source_image=Path(image))
                if extra:
                    trace.stage("postprocess", (time.perf_counter() - t) * 1000, artifacts=list(extra))
                    trace.artifacts.update(extra)
                last_error = None
                break
            except Exception as exc:  # 后处理失败 → 记录并重试
                last_error = exc
                trace.stage(
                    "postprocess_failed", (time.perf_counter() - t) * 1000,
                    attempt=attempt + 1, error=str(exc)[:200],
                )

        if last_error is not None:
            raise last_error

        trace.outcome = "ok"
        return trace, dest

    except Exception as exc:  # 失败也要留证据，别吞异常
        trace.outcome = "failed"
        trace.error_class = _classify(exc)
        trace.error = f"{type(exc).__name__}: {exc}"
        return trace, None
