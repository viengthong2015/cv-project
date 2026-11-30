"""Shared pytest fixtures for the core/ tests."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import faces  # noqa: E402

needs_models = pytest.mark.skipif(
    bool(faces.missing_models()), reason="YuNet/SFace .onnx files are not in models/"
)


@pytest.fixture
def color_img() -> np.ndarray:
    """A small random BGR image (deterministic)."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)


@pytest.fixture
def shapes_img() -> np.ndarray:
    """A textured BGR image with shapes: good for corners and keypoints."""
    rng = np.random.default_rng(1)
    img = np.full((240, 320, 3), 30, np.uint8)
    cv2.rectangle(img, (40, 40), (120, 120), (255, 255, 255), -1)
    cv2.circle(img, (220, 80), 35, (0, 200, 255), -1)
    cv2.rectangle(img, (180, 150), (290, 220), (200, 80, 40), -1)
    pts = np.array([[60, 200], [110, 150], [150, 215]], np.int32)
    cv2.fillPoly(img, [pts], (90, 255, 90))
    noise = rng.integers(0, 40, img.shape, dtype=np.uint8)
    return cv2.add(img, noise)


@pytest.fixture
def tiny_video(tmp_path: Path) -> Path:
    """A 30-frame, 10 fps MJPG .avi whose frame i has brightness 8*i."""
    path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    assert writer.isOpened()
    for i in range(30):
        writer.write(np.full((48, 64, 3), 8 * i, np.uint8))
    writer.release()
    return path
