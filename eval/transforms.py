"""Post-processing image transforms for robustness evaluation (TV3).

All functions accept and return contiguous RGB ``uint8`` numpy arrays of shape ``(H, W, 3)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np


def _ensure_rgb_uint8(img_rgb: np.ndarray) -> np.ndarray:
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3 or img_rgb.dtype != np.uint8:
        raise ValueError(f"Expected RGB uint8 (H, W, 3), got dtype={img_rgb.dtype}, shape={img_rgb.shape}")
    return np.ascontiguousarray(img_rgb)


def apply_jpeg(img_rgb: np.ndarray, quality: int = 75) -> np.ndarray:
    """Simulate social-media JPEG re-compression at the given quality [1..100]."""
    img = _ensure_rgb_uint8(img_rgb)
    q = int(quality)
    if not (1 <= q <= 100):
        raise ValueError(f"JPEG quality must be in [1, 100], got {q}")
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError("OpenCV JPEG encoding failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("OpenCV JPEG decoding failed")
    return np.ascontiguousarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))


def apply_resize(img_rgb: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """Downscale by ``scale`` (INTER_AREA) and upscale back to original size (INTER_CUBIC)."""
    img = _ensure_rgb_uint8(img_rgb)
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")
    h, w = img.shape[:2]
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    if new_w == w and new_h == h:
        return img.copy()
    down = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    up = cv2.resize(down, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(up)


def apply_gaussian_blur(img_rgb: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Apply Gaussian smoothing with standard deviation ``sigma``."""
    img = _ensure_rgb_uint8(img_rgb)
    if sigma <= 0.0:
        return img.copy()
    ksize = 2 * math.ceil(3.0 * sigma) + 1
    return np.ascontiguousarray(cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma))


def apply_median_blur(img_rgb: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Apply median filter with odd kernel size ``ksize`` >= 3."""
    img = _ensure_rgb_uint8(img_rgb)
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError(f"median ksize must be an odd integer >= 3, got {ksize}")
    return np.ascontiguousarray(cv2.medianBlur(img, ksize))


def apply_bilateral(
    img_rgb: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """Apply edge-preserving bilateral denoising filter."""
    img = _ensure_rgb_uint8(img_rgb)
    return np.ascontiguousarray(cv2.bilateralFilter(img, d, sigma_color, sigma_space))


TRANSFORM_REGISTRY: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "clean": lambda x: _ensure_rgb_uint8(x).copy(),
    "jpeg90": lambda x: apply_jpeg(x, quality=90),
    "jpeg75": lambda x: apply_jpeg(x, quality=75),
    "jpeg50": lambda x: apply_jpeg(x, quality=50),
    "resize0.75": lambda x: apply_resize(x, scale=0.75),
    "resize0.5": lambda x: apply_resize(x, scale=0.5),
    "blur1": lambda x: apply_gaussian_blur(x, sigma=1.0),
    "blur2": lambda x: apply_gaussian_blur(x, sigma=2.0),
    "median3": lambda x: apply_median_blur(x, ksize=3),
    "bilateral": lambda x: apply_bilateral(x),
}
