"""APIPS Cloaking Engine — Public Interface & Mock Implementation.

Interface contract agreed across TV2 (AI Core), TV3 (Web App & Metrics), and TV4 (Evaluation).
TV3 develops and tests the Streamlit Web App against this mock implementation right away.
When TV2 finishes the real PyTorch ArcFace + EoT + v_null + TV/LPIPS engine, replace the body
of ``protect_image`` (or switch ``USE_MOCK_ENGINE = False``) without changing any caller.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

# Preset configurations aligned with KLTN_G2_APIPS.docx (Low / Mid / High)
PROTECTION_PRESETS: dict[str, dict[str, Any]] = {
    "low": {
        "label": "Low (Ưu tiên độ mịn ảnh)",
        "eps_255": 4,
        "steps": 40,
        "target_psnr": "≥ 40 dB",
        "target_ssim": "≥ 0.97",
        "target_lpips": "≤ 0.03",
        "target_psr": "≥ 70%",
        "description": "Nhiễu cực nhẹ, giữ chất lượng ảnh gần như nguyên bản; phù hợp ảnh cần độ sắc nét tối đa.",
    },
    "mid": {
        "label": "Mid (Cân bằng — Khuyên dùng)",
        "eps_255": 6,
        "steps": 70,
        "target_psnr": "≥ 37 dB",
        "target_ssim": "≥ 0.95",
        "target_lpips": "≤ 0.06",
        "target_psr": "≥ 85%",
        "description": "Cân bằng giữa thẩm mỹ tự nhiên và khả năng chống face-swap qua nén mạng xã hội.",
    },
    "high": {
        "label": "High (Bảo vệ tối đa)",
        "eps_255": 8,
        "steps": 100,
        "target_psnr": "≥ 34 dB",
        "target_ssim": "≥ 0.92",
        "target_lpips": "≤ 0.10",
        "target_psr": "≥ 95%",
        "description": "Tăng cường khả năng kháng nén mạnh, black-box SimSwap và tiền xử lý phục hồi ảnh.",
    },
    "pgd_plain": {
        "label": "PGD Plain (Ablation Baseline)",
        "eps_255": 8,
        "steps": 100,
        "target_psnr": "—",
        "target_ssim": "—",
        "target_lpips": "—",
        "target_psr": "Baseline",
        "description": "PGD thường không EoT, chỉ dùng cho nhánh thực nghiệm đối chứng (ablation).",
    },
}


def _smooth_elliptical_mask(height: int, width: int) -> np.ndarray:
    """Mock smooth facial region mask (center ellipse with soft Gaussian-like falloff)."""
    yy, xx = np.ogrid[:height, :width]
    cy, cx = height * 0.48, width * 0.50
    ry, rx = max(1.0, height * 0.34), max(1.0, width * 0.28)
    dist_sq = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    mask = np.clip(1.0 - np.maximum(0.0, dist_sq - 0.65) / 0.55, 0.0, 1.0)
    return mask.astype(np.float32)


def protect_image(
    img_rgb: np.ndarray,
    level: str = "mid",
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply adversarial protection to an RGB uint8 portrait image.

    This is currently a **deterministic mock** implementing the exact APIPS Data Contract
    (smooth center-region perturbation bounded by L-inf <= eps_255) so TV3 can build and test
    the full Web App and metrics pipeline before TV2 merges the real PyTorch ArcFace engine.

    Args:
        img_rgb: Input portrait as RGB ``uint8`` numpy array of shape ``(H, W, 3)``.
        level: One of ``"low"``, ``"mid"``, ``"high"``, ``"pgd_plain"``.
        seed: Random seed for reproducibility.

    Returns:
        ``(protected_rgb, meta)`` where ``protected_rgb`` has the exact same shape and dtype,
        and ``meta`` contains face detection status, warnings, L-inf norm, runtime, etc.
    """
    t0 = time.perf_counter()
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3 or img_rgb.dtype != np.uint8:
        raise ValueError(f"Expected RGB uint8 (H, W, 3), got dtype={img_rgb.dtype}, shape={img_rgb.shape}")

    key = level.lower().strip()
    if key not in PROTECTION_PRESETS:
        raise ValueError(f"Unknown protection level {level!r}; expected one of {sorted(PROTECTION_PRESETS)}")

    preset = PROTECTION_PRESETS[key]
    eps = int(preset["eps_255"])
    h, w = img_rgb.shape[:2]

    # Basic sanity check for tiny images (simulating face-detection guard)
    if min(h, w) < 64:
        return img_rgb.copy(), {
            "engine": "mock",
            "level": key,
            "face_found": False,
            "det_score": 0.0,
            "pose_warning": "Ảnh quá nhỏ (< 64 px), không thể phát hiện khuôn mặt.",
            "linf_255": 0,
            "runtime_s": round(time.perf_counter() - t0, 4),
            "cos_surrogate": None,
        }

    # Generate subtle, reproducible smooth-masked perturbation within [-eps, +eps]
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-eps, eps, size=img_rgb.shape).astype(np.float32)
    mask = 1.0 if key == "pgd_plain" else _smooth_elliptical_mask(h, w)[..., None]
    delta = np.rint(noise * mask).astype(np.int16)
    delta = np.clip(delta, -eps, eps)

    protected = np.clip(img_rgb.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    linf = int(np.max(np.abs(protected.astype(np.int16) - img_rgb.astype(np.int16))))

    # Simulate pose warning on extreme aspect ratios (real engine will use 5-point SCRFD landmarks)
    aspect = max(h, w) / max(1, min(h, w))
    pose_warning = (
        "Tỷ lệ khung ảnh bất thường — hãy đảm bảo khuôn mặt chính diện, không bị che khuất nặng."
        if aspect > 2.2
        else None
    )

    elapsed = time.perf_counter() - t0
    meta: dict[str, Any] = {
        "engine": "mock",
        "level": key,
        "face_found": True,
        "det_score": 0.96,
        "pose_warning": pose_warning,
        "linf_255": linf,
        "eps_255": eps,
        "runtime_s": round(elapsed, 4),
        "cos_surrogate": None,  # Populated by TV2's real ArcFace engine
    }
    return protected, meta
