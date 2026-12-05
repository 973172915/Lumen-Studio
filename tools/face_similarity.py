"""身份相似度：换脸结果 vs 源脸（insightface 余弦相似度）。

> 0.5 基本可认，> 0.6 很像，< 0.3 基本不是同一个人。
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

PAIRS = [
    ("源脸", r"F:\portfolio\lumen\out\_in\portrait_536.png"),
    ("换脸+修复", r"F:\portfolio\lumen\out\_style\final_product.png"),
    ("只换脸", r"F:\portfolio\lumen\out\_style\faceswap_halfbody3.png"),
    ("无换脸(生成图)", r"F:\portfolio\lumen\out\_style\params\d0.45_s0.6.png"),
]


def load(path: str) -> np.ndarray | None:
    p = Path(path)
    if not p.exists():
        print(f"  缺文件: {p}")
        return None
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def main() -> int:
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))

    embs: dict[str, np.ndarray] = {}
    for name, path in PAIRS:
        img = load(path)
        if img is None:
            continue
        faces = app.get(img)
        if not faces:
            print(f"{name}: 没检测到人脸")
            continue
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        embs[name] = face.normed_embedding
        print(f"{name}: 脸 {int(face.bbox[2]-face.bbox[0])}x{int(face.bbox[3]-face.bbox[1])}")

    if "源脸" not in embs:
        print("源脸没检测到，无法比较")
        return 1

    base = embs["源脸"]
    print("\n与源脸的余弦相似度：")
    for name, emb in embs.items():
        if name == "源脸":
            continue
        sim = float(np.dot(base, emb))
        verdict = "很像" if sim > 0.6 else ("可认" if sim > 0.5 else ("偏弱" if sim > 0.35 else "基本不像"))
        print(f"  {name:14} {sim:+.3f}   {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
