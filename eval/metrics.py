"""Image quality, identity similarity, and statistical evaluation metrics for APIPS (TV3)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _validate_rgb_pair(img_a: np.ndarray, img_b: np.ndarray) -> None:
    if img_a.shape != img_b.shape:
        raise ValueError(f"Image shape mismatch: {img_a.shape} vs {img_b.shape}")
    if img_a.ndim != 3 or img_a.shape[2] != 3:
        raise ValueError(f"Expected RGB (H, W, 3) images, got {img_a.shape}")
    if img_a.dtype != np.uint8 or img_b.dtype != np.uint8:
        raise ValueError(f"Expected uint8 images, got {img_a.dtype} and {img_b.dtype}")


def calc_psnr(orig_rgb: np.ndarray, prot_rgb: np.ndarray, data_range: float = 255.0) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two RGB uint8 images."""
    _validate_rgb_pair(orig_rgb, prot_rgb)
    diff = orig_rgb.astype(np.float64) - prot_rgb.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return float(20.0 * math.log10(data_range) - 10.0 * math.log10(mse))


def calc_ssim(orig_rgb: np.ndarray, prot_rgb: np.ndarray) -> float:
    """Compute Structural Similarity Index (SSIM) between two RGB uint8 images."""
    from skimage.metrics import structural_similarity

    _validate_rgb_pair(orig_rgb, prot_rgb)
    min_side = min(orig_rgb.shape[0], orig_rgb.shape[1])
    win_size = min(7, min_side if min_side % 2 == 1 else min_side - 1)
    win_size = max(3, win_size)
    score = structural_similarity(
        orig_rgb,
        prot_rgb,
        channel_axis=2,
        data_range=255,
        win_size=win_size,
    )
    return float(score)


def calc_linf(orig_rgb: np.ndarray, prot_rgb: np.ndarray) -> int:
    """Compute maximum absolute per-channel pixel perturbation in [0, 255] integer levels."""
    _validate_rgb_pair(orig_rgb, prot_rgb)
    return int(np.max(np.abs(prot_rgb.astype(np.int16) - orig_rgb.astype(np.int16))))


def make_perturbation_vis(orig_rgb: np.ndarray, prot_rgb: np.ndarray, gain: float = 10.0) -> np.ndarray:
    """Amplify |prot - orig| by ``gain`` for visual inspection (returns RGB uint8)."""
    _validate_rgb_pair(orig_rgb, prot_rgb)
    diff = np.abs(prot_rgb.astype(np.float32) - orig_rgb.astype(np.float32)) * float(gain)
    return np.clip(np.rint(diff), 0, 255).astype(np.uint8)


class LPIPSMetric:
    """Lazy-loaded LPIPS perceptual distance metric (AlexNet backbone by default)."""

    def __init__(self, net: str = "alex", device: str = "cpu") -> None:
        self.net = net
        self.device = device
        self._model: Any = None

    @staticmethod
    def is_available() -> bool:
        try:
            import lpips  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            return False
        return True

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import lpips

        self._model = lpips.LPIPS(net=self.net, verbose=False).to(self.device)
        self._model.eval()

    def __call__(self, orig_rgb: np.ndarray, prot_rgb: np.ndarray) -> float:
        import torch

        _validate_rgb_pair(orig_rgb, prot_rgb)
        self._ensure_loaded()

        def _to_norm_tensor(img: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0).float()
            return (t / 255.0) * 2.0 - 1.0

        with torch.no_grad():
            ta = _to_norm_tensor(orig_rgb).to(self.device)
            tb = _to_norm_tensor(prot_rgb).to(self.device)
            return float(self._model(ta, tb).item())


def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D identity embedding vectors."""
    a = np.asarray(emb_a, dtype=np.float64).reshape(-1)
    b = np.asarray(emb_b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Embedding shape mismatch: {a.shape} vs {b.shape}")
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Cannot compute cosine similarity for a zero-norm vector")
    return float(np.dot(a, b) / (norm_a * norm_b))


def calc_psr(cos_scores: np.ndarray | list[float], tau: float) -> float:
    """Protection Success Rate (PSR in [0, 1]): fraction of valid swaps with similarity < tau."""
    arr = np.asarray(cos_scores, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return float("nan")
    return float(np.mean(valid < tau))


def calibrate_threshold_far(impostor_scores: np.ndarray | list[float], target_far: float = 0.01) -> float:
    """Compute smallest verification threshold tau (accept iff sim >= tau) with FAR <= target_far."""
    if not (0.0 < target_far < 1.0):
        raise ValueError(f"target_far must be in (0, 1), got {target_far}")
    imp = np.sort(np.asarray(impostor_scores, dtype=np.float64))[::-1]
    if imp.size == 0:
        raise ValueError("impostor_scores cannot be empty")
    k = int(math.floor(target_far * imp.size))
    if k == 0:
        return float(np.nextafter(imp[0], np.inf))
    if k >= imp.size:
        return float(imp[-1])
    return float(0.5 * (imp[k - 1] + imp[k]))


def bootstrap_ci(
    values: np.ndarray | list[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return ``(mean, ci_low, ci_high)`` percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, valid.size, size=(n_boot, valid.size))
    means = valid[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return float(valid.mean()), lo, hi
