"""Tests for core/features.py (corners, template matching, ORB/SIFT)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from core import features as feat
from core import image_ops as ops


def test_harris_finds_square_corners():
    img = np.zeros((100, 100), np.uint8)
    img[30:70, 30:70] = 255
    pts = feat.harris_corners(img, block_size=2, ksize=3, k=0.04, thresh_ratio=0.1)
    assert len(pts) >= 4
    for corner in [(30, 30), (69, 30), (30, 69), (69, 69)]:
        d = np.min(np.hypot(pts[:, 0] - corner[0], pts[:, 1] - corner[1]))
        assert d < 4


def test_shi_tomasi_respects_max_corners(shapes_img):
    pts = feat.shi_tomasi_corners(ops.to_gray(shapes_img), max_corners=10, quality=0.01, min_distance=5)
    assert 0 < len(pts) <= 10
    assert pts.shape[1] == 2


@pytest.mark.parametrize("method", list(feat.TEMPLATE_METHODS))
def test_template_match_finds_location(color_img, method):
    gray = ops.to_gray(color_img)
    tpl = gray[20:35, 30:50]
    res = feat.template_match(gray, tpl, method)
    assert res.top_left == (30, 20)
    assert res.result_map.shape == (gray.shape[0] - 15 + 1, gray.shape[1] - 20 + 1)


def test_template_larger_than_image_raises(color_img):
    gray = ops.to_gray(color_img)
    with pytest.raises(ValueError):
        feat.template_match(gray, np.zeros((100, 100), np.uint8))


@pytest.mark.parametrize("method", ["ORB", "SIFT"])
def test_detect_keypoints(shapes_img, method):
    kps, desc, secs = feat.detect_keypoints(ops.to_gray(shapes_img), method, n_features=300)
    assert len(kps) > 0
    assert desc is not None and desc.shape[0] == len(kps)
    assert secs >= 0


@pytest.mark.parametrize("method", ["ORB", "SIFT"])
def test_match_identical_images_has_many_good_matches(shapes_img, method):
    g = ops.to_gray(shapes_img)
    res = feat.match_features(g, g, method, ratio=0.75)
    assert res.n_kp1 > 0 and res.n_kp2 > 0
    assert len(res.good) >= 0.5 * min(res.n_kp1, res.n_kp2)


def test_stricter_ratio_keeps_fewer_matches(shapes_img):
    g1 = ops.to_gray(shapes_img)
    g2 = ops.to_gray(ops.rotate_scale(shapes_img, 30, 0.9))
    strict = feat.match_features(g1, g2, "ORB", ratio=0.5)
    loose = feat.match_features(g1, g2, "ORB", ratio=0.95)
    assert len(strict.good) <= len(loose.good)


def test_draw_matches_returns_side_by_side_image(shapes_img):
    g = ops.to_gray(shapes_img)
    res = feat.match_features(g, g, "ORB")
    out = feat.draw_matches(shapes_img, res.kp1, shapes_img, res.kp2, res.good)
    assert out.shape[0] == shapes_img.shape[0]
    assert out.shape[1] == 2 * shapes_img.shape[1]


def test_invariance_curve_one_value_per_angle(shapes_img):
    angles = [0, 45, 90]
    counts = feat.invariance_curve(ops.to_gray(shapes_img), "ORB", angles=angles)
    assert len(counts) == len(angles)
    assert counts[0] >= counts[1]
    assert all(isinstance(c, int) for c in counts)


def test_scale_curve_one_value_per_scale(shapes_img):
    scales = [0.5, 1.0, 2.0]
    counts = feat.scale_curve(ops.to_gray(shapes_img), "SIFT", scales=scales)
    assert len(counts) == len(scales)
    assert counts[1] == max(counts)


def test_draw_rect_marks_only_a_copy(color_img):
    before = color_img.copy()
    out = feat.draw_rect(color_img, (10, 5), (20, 15), color=(0, 255, 0), thickness=1)
    assert np.array_equal(color_img, before)
    assert tuple(out[5, 10]) == (0, 255, 0) and tuple(out[19, 29]) == (0, 255, 0)


def test_harris_uses_non_maximum_suppression():
    img = np.zeros((100, 100), np.uint8)
    img[30:70, 30:70] = 255
    img = cv2.GaussianBlur(img, (9, 9), 3)  # soft corners -> wide response blobs
    pts = feat.harris_corners(img, block_size=2, ksize=3, k=0.04, thresh_ratio=0.01)
    assert 4 <= len(pts) <= 8  # one point per corner, not every pixel above the threshold
