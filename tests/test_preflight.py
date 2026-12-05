"""准入检查的测试（纯函数，注入人脸框，不依赖真实检测器）。"""

from __future__ import annotations

from lumen.spec.preflight import evaluate_faces

W, H = 600, 800


def _face(w=200, h=250, x=200, y=150):
    return (x, y, x + w, y + h)


def test_single_good_face_passes():
    report = evaluate_faces((W, H), [_face()])
    assert report.passed, [f.as_dict() for f in report.findings]
    assert report.reason == ""


def test_no_face_rejected():
    report = evaluate_faces((W, H), [])
    assert not report.passed
    assert "没有检测到正脸" in report.reason


def test_multiple_faces_rejected():
    report = evaluate_faces((W, H), [_face(), _face(x=380, y=200, w=150, h=180)])
    assert not report.passed
    assert any(f.id == "IN-02" and not f.passed for f in report.findings)
    assert "多张脸" in report.reason


def test_face_too_small_rejected():
    report = evaluate_faces((W, H), [_face(w=60, h=70)])
    assert not report.passed
    assert any(f.id == "IN-03" and not f.passed for f in report.findings)
    assert "人脸太小" in report.reason


def test_face_too_large_rejected():
    report = evaluate_faces((W, H), [_face(w=500, h=700, x=50, y=50)])
    assert not report.passed
    assert "人脸太大" in report.reason


def test_tiny_face_pixels_rejected():
    # 占比刚好在区间内，但绝对像素太小（会糊）
    report = evaluate_faces((1200, 1600), [_face(w=70, h=50)])
    assert not report.passed
    assert any(f.id == "IN-04" and not f.passed for f in report.findings)


def test_report_serializes():
    data = evaluate_faces((W, H), [_face()]).as_dict()
    assert data["passed"] is True
    assert len(data["findings"]) >= 4
    assert data["faces"][0][2] > data["faces"][0][0]
