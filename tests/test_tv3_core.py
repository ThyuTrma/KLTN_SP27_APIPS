"""Unit tests for TV3 evaluation metrics, transforms, and core engine contract."""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.cloaker import PROTECTION_PRESETS, protect_image
from eval.metrics import (
    bootstrap_ci,
    calc_linf,
    calc_psnr,
    calc_psr,
    calc_ssim,
    calibrate_threshold_far,
    cosine_similarity,
    make_perturbation_vis,
)
from eval.transforms import TRANSFORM_REGISTRY, apply_gaussian_blur, apply_jpeg, apply_resize


def _sample_portrait(h: int = 160, w: int = 128) -> np.ndarray:
    rng = np.random.default_rng(42)
    base = np.linspace(40, 210, w, dtype=np.float32)[None, :, None]
    grad = np.broadcast_to(base, (h, w, 3)).copy()
    noise = rng.integers(-15, 16, size=(h, w, 3))
    return np.clip(grad + noise, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- Metrics tests


def test_psnr_ssim_linf_identical_images():
    img = _sample_portrait()
    assert math.isinf(calc_psnr(img, img))
    assert calc_ssim(img, img) == pytest.approx(1.0, abs=1e-6)
    assert calc_linf(img, img) == 0


def test_psnr_ssim_linf_perturbed_image():
    img = _sample_portrait()
    perturbed = np.clip(img.astype(np.int16) + 4, 0, 255).astype(np.uint8)
    psnr = calc_psnr(img, perturbed)
    ssim = calc_ssim(img, perturbed)
    assert 30.0 < psnr < 45.0
    assert 0.90 < ssim < 1.0
    assert calc_linf(img, perturbed) <= 4
    vis = make_perturbation_vis(img, perturbed, gain=10.0)
    assert vis.shape == img.shape and vis.dtype == np.uint8 and vis.max() > 0


def test_cosine_psr_calibration_bootstrap():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    assert cosine_similarity(a, a) == pytest.approx(1.0)
    assert cosine_similarity(a, b) == pytest.approx(0.0)
    assert cosine_similarity(a, -a) == pytest.approx(-1.0)

    impostors = np.linspace(-0.2, 0.3, 1000)
    tau = calibrate_threshold_far(impostors, target_far=0.01)
    assert np.mean(impostors >= tau) <= 0.01

    scores = [0.05, 0.10, 0.40, 0.50]
    assert calc_psr(scores, tau=0.20) == pytest.approx(0.5)

    mean, lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=500, seed=0)
    assert lo <= mean <= hi


# ----------------------------------------------------------------------------- Transforms tests


@pytest.mark.parametrize("name", list(TRANSFORM_REGISTRY.keys()))
def test_all_transforms_preserve_shape_and_dtype(name: str):
    img = _sample_portrait()
    out = TRANSFORM_REGISTRY[name](img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert out.flags["C_CONTIGUOUS"]


def test_transforms_validation():
    img = _sample_portrait()
    with pytest.raises(ValueError):
        apply_jpeg(img, quality=0)
    with pytest.raises(ValueError):
        apply_resize(img, scale=0.0)
    assert np.array_equal(apply_gaussian_blur(img, sigma=0.0), img)


# ----------------------------------------------------------------------------- Mock Engine Contract tests


@pytest.mark.parametrize("level", ["low", "mid", "high", "pgd_plain"])
def test_mock_engine_respects_linf_budget_and_determinism(level: str):
    img = _sample_portrait()
    out1, meta1 = protect_image(img, level=level, seed=7)
    out2, _ = protect_image(img, level=level, seed=7)

    assert np.array_equal(out1, out2)
    assert out1.shape == img.shape and out1.dtype == np.uint8
    assert meta1["face_found"] is True
    assert calc_linf(img, out1) <= PROTECTION_PRESETS[level]["eps_255"]
    assert meta1["linf_255"] == calc_linf(img, out1)
