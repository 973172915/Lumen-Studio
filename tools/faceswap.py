"""自实现换脸：insightface 检测 + inswapper_128 推理 + 软融合回贴。

为什么自己写：ReActor 仓库被 GitHub 封了（inswapper 许可问题），
但模型本身可用，推理流程是公开的（roop / facefusion 的实现思路）：
1. insightface 检出源脸（要复制的脸）和目标脸（要被替换的脸）；
2. 用目标脸的 5 个关键点做 128x128 对齐；
3. inswapper_128 输入 (target 对齐图, source 归一化 embedding)，输出替换后的 128 脸；
4. 逆变换回贴到原图，边缘用羽化 mask 融合。

用法：
    python tools/faceswap.py --source 源脸.png --target 目标图.png --out 结果.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

INSWAPPER_CANDIDATES = [
    r"F:\Comfy-Desktop\ComfyUI-Shared\models\insightface\inswapper_128.onnx",
    r"F:\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\models\insightface\inswapper_128.onnx",
]


def load_swapper(path: str | None = None):
    import onnxruntime as ort

    candidates = [Path(path)] if path else [Path(p) for p in INSWAPPER_CANDIDATES]
    model = next((p for p in candidates if p and p.exists()), None)
    if model is None:
        raise FileNotFoundError(
            "找不到 inswapper_128.onnx；放到以下任一位置：\n  "
            + "\n  ".join(INSWAPPER_CANDIDATES)
        )
    providers = ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")
    session = ort.InferenceSession(str(model), providers=providers)
    print(f"inswapper: {model.name} ({model.stat().st_size/1024/1024:.0f} MB) providers={providers}")
    return session


def load_emap(model_path: str | Path) -> np.ndarray:
    """从 inswapper 模型里取出内置的 emap 矩阵（512x512）。

    insightface 的官方推理是：
        latent = normed_embedding @ emap
        latent /= ||latent||
    少了这一步，身份信息进不去，换脸结果和本人相似度只有 0.0x。
    """
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(model_path))
    for init in reversed(model.graph.initializer):
        if list(init.dims) == [512, 512]:
            return numpy_helper.to_array(init).astype(np.float32)
    raise RuntimeError("模型里找不到 512x512 的 emap 初始化器")


def load_app(det_size: int = 640):
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(det_size, det_size))
    return app


def pick_face(faces, prefer_largest: bool = True):
    if not faces:
        return None
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) if prefer_largest else faces[0]


def soft_mask(size: int = 128, blur: float = 4.0) -> np.ndarray:
    """128x128 的椭圆羽化 mask：只覆盖面部区域，边缘平滑过渡。"""
    mask = np.zeros((size, size), np.float32)
    cv2.ellipse(mask, (size // 2, int(size * 0.52)),
                (int(size * 0.34), int(size * 0.40)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), blur)
    return mask


def swap(image_bgr: np.ndarray, source_image_bgr: np.ndarray, app, session, emap=None, *, color_match_on: bool = True):
    """返回 (换脸后的 BGR 图, 目标脸 bbox)。只替换检测到的最大的目标脸。"""
    from insightface.utils import face_align

    src_faces = app.get(source_image_bgr)
    source_face = pick_face(src_faces)
    if source_face is None:
        raise RuntimeError("源图里没有检测到人脸")

    dst_faces = app.get(image_bgr)
    target_face = pick_face(dst_faces)
    if target_face is None:
        raise RuntimeError("目标图里没有检测到人脸")

    # 用目标脸关键点做 128 对齐（BGR）
    aimg, M = face_align.norm_crop2(image_bgr, target_face.kps, 128)

    blob = aimg.astype(np.float32) / 255.0
    blob = blob.transpose(2, 0, 1)[None]                     # 1,3,128,128
    latent = source_face.normed_embedding.reshape(1, -1)     # 1,512
    if emap is not None:
        latent = latent @ emap
        latent = latent / (np.linalg.norm(latent) + 1e-9)


    pred = session.run(None, {"target": blob, "source": latent})[0]
    if pred.ndim == 4:                                       # (1,3,128,128)
        pred = pred[0]
    fake = pred.transpose(1, 2, 0)                           # 128,128,3
    if fake.max() <= 1.5:                                    # 有的版本输出 0~1
        fake = fake * 255.0
    fake = np.clip(fake, 0, 255).astype(np.uint8)
    fake_bgr = fake                                          # inswapper 输出已是 BGR

    if color_match_on:
        # 用"原来的脸"做颜色参照，解决换脸后偏色/发灰
        fake_bgr = color_match(fake_bgr, aimg)

    inv = cv2.invertAffineTransform(M)
    h, w = image_bgr.shape[:2]
    warped = cv2.warpAffine(fake_bgr, inv, (w, h), borderValue=0.0)
    mask = cv2.warpAffine(soft_mask(), inv, (w, h))[..., None]

    out = image_bgr.astype(np.float32) * (1 - mask) + warped.astype(np.float32) * mask
    return np.clip(out, 0, 255).astype(np.uint8), target_face.bbox


def color_match(face_bgr: np.ndarray, region_bgr: np.ndarray) -> np.ndarray:
    """把脸部颜色匹配到周围皮肤（LAB 空间均值/方差对齐），解决换脸后的色差。"""
    lab_face = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_ref = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        f, r = lab_face[..., c], lab_ref[..., c]
        fs, rs = f.std(), r.std()
        if fs < 1e-3:
            continue
        lab_face[..., c] = (f - f.mean()) / fs * rs + r.mean()
    lab_face = np.clip(lab_face, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab_face, cv2.COLOR_LAB2BGR)


def refine_face(
    image_bgr: np.ndarray,
    bbox,
    *,
    comfy_url: str = "http://127.0.0.1:8188",
    denoise: float = 0.32,
    steps: int = 14,
    margin: float = 0.35,
    target: int = 512,
) -> np.ndarray:
    """用 SD 局部重绘修补人脸细节（不依赖 basicsr/GFPGAN）。"""
    import json
    import tempfile

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lumen.engine.comfy_client import ComfyClient

    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    cx1, cy1 = max(0, x1 - mx), max(0, y1 - my)
    cx2, cy2 = min(w, x2 + mx), min(h, y2 + my)
    crop = image_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return image_bgr

    ch, cw = crop.shape[:2]
    scale = target / min(ch, cw)
    big = cv2.resize(crop, (max(8, int(cw * scale)), max(8, int(ch * scale))), interpolation=cv2.INTER_LANCZOS4)

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "face.png"
        cv2.imencode(".png", big)[1].tofile(str(src))

        graph = json.loads((Path(__file__).resolve().parents[1] / "graphs" / "face_refine.v0.1.0.json").read_text(encoding="utf-8"))
        client = ComfyClient(base_url=comfy_url, job_timeout_s=900)
        if not client.available():
            print("  [refine] ComfyUI 不可用，跳过修脸")
            return image_bgr
        ckpt = client.resolve_checkpoint("sd15/v1-5-pruned-emaonly.safetensors")
        graph["2"]["inputs"]["ckpt_name"] = ckpt
        graph["6"]["inputs"]["denoise"] = float(denoise)
        graph["6"]["inputs"]["steps"] = int(steps)

        name = client.upload_image(src, filename=f"refine_{abs(hash(str(src)))}.png")
        graph["1"]["inputs"]["image"] = name
        out = Path(td) / "out.png"
        client.run(graph, output_node="8", dest=out)

        refined_big = cv2.imdecode(np.fromfile(str(out), dtype=np.uint8), cv2.IMREAD_COLOR)
        refined = cv2.resize(refined_big, (cw, ch), interpolation=cv2.INTER_LANCZOS4)

    # 羽化贴回
    mask = np.zeros((ch, cw), np.float32)
    cv2.ellipse(mask, (cw // 2, ch // 2), (int(cw * 0.42), int(ch * 0.46)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(2.0, cw * 0.03))[..., None]

    canvas = image_bgr.copy()
    region = canvas[cy1:cy2, cx1:cx2].astype(np.float32)
    blended = refined.astype(np.float32) * mask + region * (1 - mask)
    canvas[cy1:cy2, cx1:cx2] = np.clip(blended, 0, 255).astype(np.uint8)
    print(f"  [refine] 人脸区域 {cw}x{ch} -> {big.shape[1]}x{big.shape[0]} 重绘后贴回")
    return canvas


GFPGAN_CANDIDATES = [
    r"F:\Comfy-Desktop\ComfyUI-Shared\models\gfpgan\GFPGANv1.4.pth",
    r"F:\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\models\gfpgan\GFPGANv1.4.pth",
]


def refine_face_gfpgan(
    image_bgr: np.ndarray,
    bbox,
    *,
    upscale: int = 1,
    weight: float = 0.7,
    margin: float = 0.30,
    size: int = 512,
) -> np.ndarray:
    """GFPGAN 修复：传入已裁剪对齐的人脸，paste_back=False，避免下载 facexlib 检测/分割模型。"""
    # 猴子补丁：屏蔽 facexlib 构造时自动下载检测/分割模型。
    # 下载发生在 FaceRestoreHelper.__init__ 里直接调用的模块级函数上，
    # 所以要替换 facexlib.utils.face_restoration_helper 命名空间里的函数。
    try:
        import facexlib.utils.face_restoration_helper as _frh

        _noop = lambda *a, **k: None
        _frh.init_detection_model = _noop
        _frh.init_parsing_model = _noop
    except Exception as exc:  # pragma: no cover
        print(f"  [gfpgan] 补丁失败（忽略）：{exc}")

    from gfpgan import GFPGANer

    model = next((Path(p) for p in GFPGAN_CANDIDATES if Path(p).exists()), None)
    if model is None:
        print("  [gfpgan] 找不到 GFPGANv1.4.pth，跳过")
        return image_bgr

    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    cx1, cy1 = max(0, x1 - mx), max(0, y1 - my)
    cx2, cy2 = min(w, x2 + mx), min(h, y2 + my)
    crop = image_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return image_bgr

    ch, cw = crop.shape[:2]
    scale = size / min(ch, cw)
    big = cv2.resize(crop, (max(8, int(cw * scale)), max(8, int(ch * scale))),
                     interpolation=cv2.INTER_LANCZOS4)

    restorer = GFPGANer(model_path=str(model), upscale=1, arch="clean",
                        channel_multiplier=2, bg_upsampler=None)
    # has_aligned=True + paste_back=False：只用修复网络，不触发检测/分割模型下载
    _, restored_faces, _ = restorer.enhance(
        big, has_aligned=True, only_center_face=False, paste_back=False, weight=weight,
    )
    if not restored_faces:
        print("  [gfpgan] 未返回修复结果，跳过")
        return image_bgr

    fixed = cv2.resize(restored_faces[0], (cw, ch), interpolation=cv2.INTER_LANCZOS4)

    mask = np.zeros((ch, cw), np.float32)
    cv2.ellipse(mask, (cw // 2, int(ch * 0.52)), (int(cw * 0.40), int(ch * 0.44)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(2.0, cw * 0.05))[..., None]

    canvas = image_bgr.copy()
    region = canvas[cy1:cy2, cx1:cx2].astype(np.float32)
    blended = fixed.astype(np.float32) * mask + region * (1 - mask)
    canvas[cy1:cy2, cx1:cx2] = np.clip(blended, 0, 255).astype(np.uint8)
    print(f"  [gfpgan] 修复人脸 {cw}x{ch}（weight={weight}）")
    return canvas


def main() -> int:
    p = argparse.ArgumentParser(description='insightface + inswapper face swap')
    p.add_argument('--source', required=True, help='照片：提供脸')
    p.add_argument('--target', required=True, help='照片：被换脸')
    p.add_argument('--out', required=True)
    p.add_argument('--model', default=None)
    p.add_argument('--no-color-match', action='store_true')
    p.add_argument('--refine', action='store_true', help='换脸后用 SD 局部重绘修细节')
    p.add_argument('--gfpgan', action='store_true', help='换脸后用 GFPGAN 修复')
    p.add_argument('--gfpgan-weight', type=float, default=0.7)
    p.add_argument('--denoise', type=float, default=0.32)
    p.add_argument('--steps', type=int, default=14)
    args = p.parse_args()

    for path in (args.source, args.target):
        if not Path(path).exists():
            print(f'文件不存在：{path}')
            return 2

    session = load_swapper(args.model)
    emap = load_emap(next(p for p in INSWAPPER_CANDIDATES if Path(p).exists()))
    print(f'emap: {emap.shape}')
    app = load_app()

    source = cv2.imdecode(np.fromfile(args.source, dtype=np.uint8), cv2.IMREAD_COLOR)
    target = cv2.imdecode(np.fromfile(args.target, dtype=np.uint8), cv2.IMREAD_COLOR)
    print(f'源图 {source.shape[1]}x{source.shape[0]}  目标图 {target.shape[1]}x{target.shape[0]}')

    result, bbox = swap(target, source, app, session, emap, color_match_on=not args.no_color_match)
    if args.gfpgan:
        print('GFPGAN 修复中 ...')
        result = refine_face_gfpgan(result, bbox, weight=args.gfpgan_weight)
    elif args.refine:
        print(f'修脸中 denoise={args.denoise} steps={args.steps} ...')
        result = refine_face(result, bbox, denoise=args.denoise, steps=args.steps)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(cv2.imencode(out.suffix or '.png', result)[1].tobytes())
    print(f'已保存 {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
