"""Tests for core/image_ops.py (Lab image processing + pipeline preprocessing)."""
from __future__ import annotations

import numpy as np
import pytest

from core import image_ops as ops


def test_to_gray_uses_weighted_formula():
    red = np.zeros((2, 2, 3), np.uint8)
    red[..., 2] = 255  # BGR: pure red
    gray = ops.to_gray(red)
    assert gray.shape == (2, 2)
    assert abs(int(gray[0, 0]) - round(0.299 * 255)) <= 1


def test_to_gray_average_method():
    img = np.zeros((1, 1, 3), np.uint8)
    img[0, 0] = (30, 60, 90)
    assert int(ops.to_gray(img, method="average")[0, 0]) == 60


def test_to_gray_accepts_gray_input():
    g = np.full((5, 5), 77, np.uint8)
    assert np.array_equal(ops.to_gray(g), g)


def test_black_white_has_only_two_values(color_img):
    bw = ops.to_black_white(color_img, thresh=100)
    assert bw.shape == color_img.shape[:2]
    assert set(np.unique(bw)) <= {0, 255}


@pytest.mark.parametrize("method", ops.THRESHOLD_METHODS)
def test_threshold_output_shape_and_binary_values(color_img, method):
    out, used = ops.threshold(ops.to_gray(color_img), method, thresh=120, block_size=11, c=2)
    assert out.shape == color_img.shape[:2]
    assert out.dtype == np.uint8
    assert set(np.unique(out)) <= {0, 255}
    assert used is None or 0 <= used <= 255


def test_otsu_threshold_falls_between_two_levels():
    img = np.full((20, 40), 50, np.uint8)
    img[:, 20:] = 200
    out, used = ops.threshold(img, "otsu")
    assert 50 <= used < 200
    assert out[0, 0] == 0 and out[0, 39] == 255


def test_binary_inverse_is_inverse_of_binary(color_img):
    gray = ops.to_gray(color_img)
    a, _ = ops.threshold(gray, "binary", thresh=128)
    b, _ = ops.threshold(gray, "binary_inv", thresh=128)
    assert np.array_equal(a, 255 - b)


@pytest.mark.parametrize("model,names", [
    ("RGB", ["R", "G", "B"]),
    ("HSV", ["H", "S", "V"]),
    ("YCrCb", ["Y", "Cr", "Cb"]),
])
def test_split_channels_names_and_shapes(color_img, model, names):
    chans = ops.split_channels(color_img, model)
    assert [n for n, _ in chans] == names
    assert all(c.shape == color_img.shape[:2] for _, c in chans)


def test_split_channels_rgb_order():
    img = np.zeros((1, 1, 3), np.uint8)
    img[0, 0] = (10, 20, 30)  # B, G, R
    chans = dict(ops.split_channels(img, "RGB"))
    assert (chans["R"][0, 0], chans["G"][0, 0], chans["B"][0, 0]) == (30, 20, 10)


def test_gray_histogram_counts_every_pixel(color_img):
    hist = ops.gray_histogram(ops.to_gray(color_img))
    assert hist.shape == (256,)
    assert int(hist.sum()) == color_img.shape[0] * color_img.shape[1]


def test_color_histograms_have_rgb_keys(color_img):
    hists = ops.color_histograms(color_img)
    assert set(hists) == {"R", "G", "B"}
    assert all(h.shape == (256,) for h in hists.values())


def test_equalize_stretches_low_contrast_image():
    img = np.tile(np.arange(100, 121, dtype=np.uint8), (10, 1))
    eq = ops.equalize_hist(img)
    assert int(eq.max()) - int(eq.min()) > 120


def test_clahe_keeps_shape(color_img):
    out = ops.apply_clahe(ops.to_gray(color_img), clip_limit=2.0, tile=4)
    assert out.shape == color_img.shape[:2]


def test_clahe_on_y_keeps_color_shape(color_img):
    out = ops.clahe_on_y(color_img, clip_limit=2.0, tile=4)
    assert out.shape == color_img.shape
    assert out.dtype == np.uint8


@pytest.mark.parametrize("method", ops.BLUR_METHODS)
def test_blur_keeps_shape(color_img, method):
    assert ops.blur(color_img, method, ksize=5).shape == color_img.shape


def test_blur_even_kernel_is_made_odd(color_img):
    assert ops.blur(color_img, "gaussian", ksize=4).shape == color_img.shape


def test_median_removes_single_salt_pixel():
    img = np.zeros((9, 9), np.uint8)
    img[4, 4] = 255
    assert ops.blur(img, "median", ksize=3)[4, 4] == 0


def test_gaussian_denoise_reduces_noise():
    rng = np.random.default_rng(3)
    noisy = np.clip(128 + rng.normal(0, 25, (50, 50)), 0, 255).astype(np.uint8)
    assert ops.blur(noisy, "gaussian", ksize=5).std() < noisy.std()


def test_morphology_erode_shrinks_and_dilate_grows():
    img = np.zeros((30, 30), np.uint8)
    img[10:20, 10:20] = 255
    area = int((img > 0).sum())
    assert int((ops.morphology(img, "erode", ksize=3) > 0).sum()) < area
    assert int((ops.morphology(img, "dilate", ksize=3) > 0).sum()) > area


def test_opening_removes_small_speck():
    img = np.zeros((30, 30), np.uint8)
    img[10:20, 10:20] = 255
    img[2, 2] = 255
    out = ops.morphology(img, "open", ksize=3)
    assert out[2, 2] == 0 and out[15, 15] == 255


def test_sobel_x_detects_vertical_edge():
    img = np.zeros((20, 20), np.uint8)
    img[:, 10:] = 255
    assert ops.sobel(img, "x").max() > 0
    assert ops.sobel(img, "y").max() == 0
    assert ops.sobel(img, "magnitude").dtype == np.uint8


def test_laplacian_and_canny_shapes(color_img):
    gray = ops.to_gray(color_img)
    assert ops.laplacian(gray).shape == gray.shape
    edges = ops.canny(gray, 50, 150)
    assert edges.shape == gray.shape
    assert set(np.unique(edges)) <= {0, 255}


def test_resize_to_width_never_upscales(color_img):
    assert ops.resize_to_width(color_img, 40).shape[:2] == (30, 40)
    assert ops.resize_to_width(color_img, 500).shape == color_img.shape


def test_resize_max_side(color_img):
    out = ops.resize_max_side(color_img, 40)
    assert max(out.shape[:2]) == 40


def test_rotate_scale_keeps_whole_image(color_img):
    out = ops.rotate_scale(color_img, angle=90, scale=1.0)
    assert out.shape[:2] == (80, 60)
    assert ops.rotate_scale(color_img, 0, 2.0).shape[:2] == (120, 160)


def test_add_noise_changes_image_but_keeps_shape(color_img):
    for kind in ("gaussian", "salt_pepper"):
        noisy = ops.add_noise(color_img, kind, amount=0.1, seed=0)
        assert noisy.shape == color_img.shape
        assert not np.array_equal(noisy, color_img)
    assert np.array_equal(ops.add_noise(color_img, "none"), color_img)
