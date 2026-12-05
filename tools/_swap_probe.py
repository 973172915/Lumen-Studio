"""探针：inswapper 到底该喂 raw embedding 还是 normed embedding？

对同一张目标图分别用两种 embedding 换脸，再用 insightface 量身份相似度。
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from faceswap import load_app, load_swapper, pick_face  # noqa: E402
from insightface.utils import face_align  # noqa: E402


def do_swap(image, source_face, target_face, session, embedding) -> np.ndarray:
    aimg, M = face_align.norm_crop2(image, target_face.kps, 128)
    blob = (aimg.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    latent = embedding.reshape(1, -1).astype(np.float32)

    pred = session.run(None, {"target": blob, "source": latent})[0]
    if pred.ndim == 4:
        pred = pred[0]
    fake = pred.transpose(1, 2, 0)
    if fake.max() <= 1.5:
        fake = fake * 255.0
    fake = np.clip(fake, 0, 255).astype(np.uint8)

    inv = cv2.invertAffineTransform(M)
    h, w = image.shape[:2]
    warped = cv2.warpAffine(fake, inv, (w, h), borderValue=0.0)
    mask = np.zeros((128, 128), np.float32)
    cv2.ellipse(mask, (64, 66), (44, 51), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 4.0)
    mask = cv2.warpAffine(mask, inv, (w, h))[..., None]
    out = image.astype(np.float32) * (1 - mask) + warped.astype(np.float32) * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def sim(app, img, ref) -> float:
    faces = app.get(img)
    if not faces:
        return float("nan")
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return float(np.dot(ref, face.normed_embedding))


def main() -> int:
    src_path = r"F:\portfolio\lumen\out\_in\portrait_536.png"
    dst_path = r"F:\portfolio\lumen\out\_style\params\d0.45_s0.6.png"

    app = load_app()
    session = load_swapper()

    source = cv2.imdecode(np.fromfile(src_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    target = cv2.imdecode(np.fromfile(dst_path, dtype=np.uint8), cv2.IMREAD_COLOR)

    src_face = pick_face(app.get(source))
    dst_face = pick_face(app.get(target))
    ref = src_face.normed_embedding
    print(f"源脸 embedding: raw norm={np.linalg.norm(src_face.embedding):.3f}")

    modes = {
        "normed": src_face.normed_embedding,
        "raw": src_face.embedding,
        "raw_l2": src_face.embedding / (np.linalg.norm(src_face.embedding) + 1e-9) * 12.0,
    }
    for name, emb in modes.items():
        out = do_swap(target, src_face, dst_face, session, emb)
        s = sim(app, out, ref)
        print(f"  {name:8} -> 相似度 {s:+.3f}")
        cv2.imencode(".png", out)[1].tofile(rf"F:\portfolio\lumen\out\_style\probe_{name}.png")
    print("对照：原始目标图 相似度 %.3f" % sim(app, target, ref))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
