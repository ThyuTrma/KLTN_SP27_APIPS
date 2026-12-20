"""Image protection engine interface, mock implementation, and real-engine adapter.

Core contract:
    protect(image_bytes: bytes, level: "low" | "mid" | "high") -> ProtectResult
"""

from __future__ import annotations

import io
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

Level = Literal["low", "mid", "high"]
VALID_LEVELS: tuple[Level, ...] = ("low", "mid", "high")

ProgressCallback = Callable[[int, str], None]
CancelCheck = Callable[[], bool]


class JobCancelledError(Exception):
    """Raised when a running protection job is cancelled by the user."""


@dataclass(frozen=True)
class ProtectResult:
    """Output of a single portrait protection run."""

    protected_bytes: bytes
    psnr: float
    ssim: float
    lpips: float | None
    runtime_seconds: float


class ProtectionEngine(Protocol):
    """Interface implemented by both the mock engine and the real PyTorch ArcFace engine."""

    name: str

    def protect(
        self,
        image_bytes: bytes,
        level: Level,
        *,
        on_progress: ProgressCallback | None = None,
        is_cancelled: CancelCheck | None = None,
    ) -> ProtectResult:
        """Protect an in-memory image and return clean metadata-free PNG bytes and metrics."""


def _compute_psnr(orig: np.ndarray, prot: np.ndarray) -> float:
    diff = orig.astype(np.float64) - prot.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return float(20.0 * math.log10(255.0) - 10.0 * math.log10(mse))


def _compute_ssim(orig: np.ndarray, prot: np.ndarray) -> float:
    min_side = min(orig.shape[0], orig.shape[1])
    win = min(7, min_side if min_side % 2 == 1 else min_side - 1)
    win = max(3, win)
    return float(structural_similarity(orig, prot, channel_axis=2, data_range=255, win_size=win))


def _encode_clean_png(rgb: np.ndarray) -> bytes:
    """Encode RGB uint8 image into PNG bytes in RAM with zero EXIF / text metadata."""
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def _decode_clean_rgb(image_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(image_bytes)) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))


def _soft_portrait_mask(h: int, w: int) -> np.ndarray:
    """Smooth elliptical center mask simulating facial-region perturbation weighting."""
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h * 0.46, w * 0.50
    ry, rx = max(1.0, h * 0.34), max(1.0, w * 0.28)
    dist_sq = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    mask = np.clip(1.0 - np.maximum(0.0, dist_sq - 0.6) / 0.55, 0.0, 1.0)
    return mask.astype(np.float32)


class MockProtectionEngine:
    """End-to-end mock engine for UI, job-queue, and integration testing.

    Applies a faint, level-bounded random pattern in memory, strips metadata, computes
    genuine PSNR/SSIM, and simulates multi-stage progress so polling and cancellation
    can be tested realistically before the PyTorch ArcFace engine is plugged in.
    """

    name = "mock"
    _EPS_BY_LEVEL: dict[Level, int] = {"low": 3, "mid": 5, "high": 8}
    _STAGES: tuple[tuple[int, str], ...] = (
        (18, "Checking portrait alignment in memory"),
        (45, "Building invisible protective layer"),
        (76, "Smoothing visual details"),
        (94, "Removing hidden metadata and preparing download"),
    )

    def __init__(self, step_delay_s: float = 0.65) -> None:
        self.step_delay_s = max(0.0, float(step_delay_s))

    def _sleep_cancellable(self, seconds: float, is_cancelled: CancelCheck | None) -> None:
        if seconds <= 0.0:
            if is_cancelled and is_cancelled():
                raise JobCancelledError("Cancelled by user")
            return
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if is_cancelled and is_cancelled():
                raise JobCancelledError("Cancelled by user")
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    def protect(
        self,
        image_bytes: bytes,
        level: Level,
        *,
        on_progress: ProgressCallback | None = None,
        is_cancelled: CancelCheck | None = None,
    ) -> ProtectResult:
        if level not in VALID_LEVELS:
            raise ValueError(f"Unsupported level {level!r}")

        t0 = time.perf_counter()
        orig_rgb = _decode_clean_rgb(image_bytes)

        for pct, message in self._STAGES:
            if is_cancelled and is_cancelled():
                raise JobCancelledError("Cancelled by user")
            if on_progress:
                on_progress(pct, message)
            self._sleep_cancellable(self.step_delay_s, is_cancelled)

        if is_cancelled and is_cancelled():
            raise JobCancelledError("Cancelled by user")

        eps = self._EPS_BY_LEVEL[level]
        h, w = orig_rgb.shape[:2]
        rng = np.random.default_rng(abs(hash((h, w, level))) % (2**32))
        pattern = rng.uniform(-eps, eps, size=orig_rgb.shape).astype(np.float32)
        mask = _soft_portrait_mask(h, w)[..., None]
        delta = np.clip(np.rint(pattern * mask), -eps, eps).astype(np.int16)
        protected_rgb = np.clip(orig_rgb.astype(np.int16) + delta, 0, 255).astype(np.uint8)

        protected_bytes = _encode_clean_png(protected_rgb)
        psnr = _compute_psnr(orig_rgb, protected_rgb)
        ssim = _compute_ssim(orig_rgb, protected_rgb)
        elapsed = round(time.perf_counter() - t0, 3)

        if on_progress:
            on_progress(100, "Protection complete")

        return ProtectResult(
            protected_bytes=protected_bytes,
            psnr=round(psnr, 2) if math.isfinite(psnr) else 99.0,
            ssim=round(ssim, 4),
            lpips=None,  # Computed when LPIPS / PyTorch real engine is enabled
            runtime_seconds=elapsed,
        )


class RealProtectionEngine:
    """Adapter that connects the web backend to the external PyTorch / ArcFace engine module.

    Expected external module signature (for example in ``APIPS/engine/cloaker.py``):
        protect_image(img_rgb: np.ndarray, level: str) -> tuple[np.ndarray, dict]
    or a module exposing ``protect(image_bytes: bytes, level: str) -> ProtectResult``.
    """

    name = "real"

    def __init__(self) -> None:
        self._loaded_fn = None

    def _load_backend(self):
        if self._loaded_fn is not None:
            return self._loaded_fn
        try:
            # Look for the external APIPS core engine module in the parent repository
            from engine import real_cloaker  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Real protection engine module is not installed yet. "
                "Provide `engine/real_cloaker.py` with `protect(image_bytes, level)` "
                "or run with APIPS_ENGINE=mock."
            ) from exc
        self._loaded_fn = real_cloaker.protect
        return self._loaded_fn

    def protect(
        self,
        image_bytes: bytes,
        level: Level,
        *,
        on_progress: ProgressCallback | None = None,
        is_cancelled: CancelCheck | None = None,
    ) -> ProtectResult:
        if is_cancelled and is_cancelled():
            raise JobCancelledError("Cancelled by user")
        if on_progress:
            on_progress(15, "Loading protection engine")
        protect_fn = self._load_backend()
        if on_progress:
            on_progress(40, "Applying ArcFace-guided protection")
        result = protect_fn(image_bytes=image_bytes, level=level)
        if is_cancelled and is_cancelled():
            raise JobCancelledError("Cancelled by user")
        if on_progress:
            on_progress(100, "Protection complete")
        return result


def build_engine(mode: str, mock_step_delay_s: float = 0.65) -> ProtectionEngine:
    """Factory controlled by the single ``APIPS_ENGINE`` setting."""
    if mode == "mock":
        return MockProtectionEngine(step_delay_s=mock_step_delay_s)
    if mode == "real":
        return RealProtectionEngine()
    raise ValueError(f"Unknown engine mode: {mode!r}")
