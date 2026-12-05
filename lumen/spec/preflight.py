"""输入准入检查：在跑图之前判断"这张照片能不能用来做证件照"。

为什么要有这一层：
- 一次证件照要跑 6 秒（不换装）到 80 秒（换装），不合格的图白跑很贵；
- 用户更想知道"为什么不行"，而不是等一分钟拿到一张歪图。

检查项（都可量化）：
1. 检测到人脸（否则后面的检测/裁剪全错）
2. 人脸数量 = 1（多人合照会被当成背景重绘）
3. 人脸占比在合理区间（太小裁出来糊，太大说明没有身体）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image


@dataclass
class InputFinding:
    id: str
    name: str
    passed: bool
    value: float | int | None = None
    threshold: str = ""
    detail: str = ""

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "passed": self.passed,
            "value": self.value,
            "threshold": self.threshold,
            "detail": self.detail,
        }


@dataclass
class InputReport:
    findings: list[InputFinding] = field(default_factory=list)
    faces: list[tuple[int, int, int, int]] = field(default_factory=list)
    detector: str = "none"

    @property
    def passed(self) -> bool:
        return all(f.passed for f in self.findings)

    @property
    def reason(self) -> str:
        """第一条不通过的原因（给用户看的一句话）。"""
        for f in self.findings:
            if not f.passed:
                return f.detail or f"{f.name}不满足：{f.threshold}"
        return ""

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "detector": self.detector,
            "faces": [list(f) for f in self.faces],
            "findings": [f.as_dict() for f in self.findings],
        }


def evaluate_faces(
    image_size: tuple[int, int],
    faces: list[tuple[int, int, int, int]],
    *,
    face_ratio: tuple[float, float] = (0.25, 0.65),
    max_faces: int = 1,
    min_face_px: int = 60,
) -> InputReport:
    """纯函数：给定图片尺寸和检测到的人脸框，产出准入结论（方便单测）。"""
    w, h = image_size
    report = InputReport(faces=list(faces), detector="injected")

    # 1) 是否检测到人脸
    report.findings.append(
        InputFinding(
            "IN-01", "检测到人脸", len(faces) >= 1,
            len(faces), "≥ 1",
            "没有检测到正脸：请上传正脸、五官无遮挡的照片" if not faces else f"检测到 {len(faces)} 张脸",
        )
    )

    # 2) 人脸数量
    report.findings.append(
        InputFinding(
            "IN-02", "单人照片", len(faces) <= max_faces,
            len(faces), f"≤ {max_faces}",
            "检测到多张脸：请只保留一个人（合照会被当成背景重绘）" if len(faces) > max_faces
            else "单人",
        )
    )

    # 3) 人脸占比 + 最小脸尺寸
    if faces:
        heights = [f[3] - f[1] for f in faces]
        widths = [f[2] - f[0] for f in faces]
        face_h = max(heights)
        ratio = face_h / max(1, h)
        lo, hi = face_ratio
        if ratio < lo:
            msg = f"人脸太小（占画面 {ratio:.2f} < {lo}）：请靠近镜头或换一张"
        elif ratio > hi:
            msg = f"人脸太大（占画面 {ratio:.2f} > {hi}）：请离镜头远一些，留出肩膀"
        else:
            msg = f"人脸占比 {ratio:.2f}"
        report.findings.append(
            InputFinding("IN-03", "人脸占比", lo <= ratio <= hi, round(ratio, 3), f"{lo}~{hi}", msg)
        )

        min_side = min(max(widths), max(heights))
        report.findings.append(
            InputFinding(
                "IN-04", "人脸像素足够", min_side >= min_face_px, min_side, f"≥ {min_face_px}",
                f"人脸约 {min_side}px" + ("（太小，出图会糊）" if min_side < min_face_px else ""),
            )
        )
    else:
        report.findings.append(
            InputFinding("IN-03", "人脸占比", False, None, f"{face_ratio[0]}~{face_ratio[1]}", "没有检测到人脸")
        )
        report.findings.append(
            InputFinding("IN-04", "人脸像素足够", False, None, f"≥ {min_face_px}", "没有检测到人脸")
        )

    return report


def check_input(
    path: str | Path,
    *,
    face_ratio: tuple[float, float] = (0.25, 0.65),
    max_faces: int = 1,
    min_face_px: int = 60,
) -> InputReport:
    """真实检查：用 OpenCV Haar 检测正脸，然后跑规则。"""
    from .geometry import face_bbox_cv2

    with Image.open(path) as im:
        img = im.convert("RGB")
        size = img.size

    faces: list[tuple[int, int, int, int]] = []
    detector = "none"
    try:
        import cv2

        import numpy as np

        arr = np.asarray(img)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if not cascade.empty():
            found = cascade.detectMultiScale(
                gray, scaleFactor=1.08, minNeighbors=5,
                minSize=(max(24, size[0] // 12), max(24, size[1] // 12)),
            )
            faces = [(int(x), int(y), int(x + fw), int(y + fh)) for x, y, fw, fh in found]
            detector = "opencv-haar"
    except Exception:  # 没装 cv2 就退化成"检测不到"
        pass

    report = evaluate_faces(
        size, faces,
        face_ratio=face_ratio, max_faces=max_faces, min_face_px=min_face_px,
    )
    report.detector = detector
    return report
