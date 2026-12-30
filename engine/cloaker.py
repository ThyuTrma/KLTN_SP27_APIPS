from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from insightface.utils import face_align

from .align import differentiable_warp_112
from .eot import apply_eot
from .losses import compute_spatial_mask, generate_orthogonal_null, total_variation_loss
from .models import device, face_app, get_arcface_emb, lpips_fn
from .presets import PROTECTION_CONFIGS, PROTECTION_PRESETS

def _check_pose_warning(kps: np.ndarray, det_score: float) -> str | None:
    if det_score < 0.65:
        return "Độ tin cậy nhận diện thấp (ảnh mờ hoặc bị che khuất)."
    left_eye, right_eye, nose = kps[0], kps[1], kps[2]
    eye_dist = np.linalg.norm(right_eye - left_eye) + 1e-6
    nose_offset = abs((nose[0] - (left_eye[0] + right_eye[0]) / 2.0)) / eye_dist
    if nose_offset > 0.35:
        return "Khuôn mặt đang nghiêng nhiều, hiệu quả bảo vệ có thể giảm."
    return None

def protect_image(
    img_rgb: np.ndarray,
    level: str = "mid",
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    t0 = time.perf_counter()

    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3 or img_rgb.dtype != np.uint8:
        raise ValueError(f"Expected RGB uint8 (H, W, 3), got dtype={img_rgb.dtype}, shape={img_rgb.shape}")

    key = level.lower().strip()
    if key not in PROTECTION_CONFIGS:
        raise ValueError(f"Unknown protection level {level!r}; expected one of {sorted(PROTECTION_CONFIGS)}")

    h_orig, w_orig = img_rgb.shape[:2]
    if max(h_orig, w_orig) > 1024:
        scale_limit = 1024.0 / max(h_orig, w_orig)
        img_rgb = cv2.resize(
            img_rgb,
            (int(w_orig * scale_limit), int(h_orig * scale_limit)),
            interpolation=cv2.INTER_AREA,
        )

    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = PROTECTION_CONFIGS[key]
    eps_255 = PROTECTION_PRESETS[key]["eps_255"]

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    faces = face_app.get(img_bgr)
    if len(faces) == 0:
        return img_rgb.copy(), {
            "engine": "pytorch_arcface",
            "level": key,
            "face_found": False,
            "det_score": 0.0,
            "pose_warning": "Không tìm thấy khuôn mặt trong ảnh.",
            "linf_255": 0,
            "eps_255": eps_255,
            "runtime_s": round(time.perf_counter() - t0, 4),
            "cos_surrogate": None,
        }

    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    det_score = float(face.det_score)
    pose_warning = _check_pose_warning(face.kps, det_score)

    x1, y1, x2, y2 = face.bbox.astype(int)
    h_img, w_img, _ = img_rgb.shape
    pad_w, pad_h = int((x2 - x1) * 0.15), int((y2 - y1) * 0.15)
    x1, y1 = max(0, x1 - pad_w), max(0, y1 - pad_h)
    x2, y2 = min(w_img, x2 + pad_w), min(h_img, y2 + pad_h)

    kps_crop = face.kps.copy()
    kps_crop[:, 0] -= x1
    kps_crop[:, 1] -= y1
    _, M_crop = face_align.norm_crop2(img_bgr[y1:y2, x1:x2], kps_crop, image_size=112)

    face_crop_rgb = img_rgb[y1:y2, x1:x2]
    x_orig = torch.from_numpy(face_crop_rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)

    spatial_mask = compute_spatial_mask(x_orig, device) if cfg["use_mask"] else torch.ones_like(x_orig[:, :1, :, :])

    with torch.no_grad():
        orig_112 = differentiable_warp_112(x_orig, M_crop, device, 112)
        orig_emb = get_arcface_emb(orig_112)
        target_emb = generate_orthogonal_null(orig_emb) if cfg["use_vnull"] else None

    epsilon, alpha, steps = cfg["epsilon"], cfg["alpha"], cfg["steps"]
    delta = torch.zeros_like(x_orig).uniform_(-epsilon * 0.5, epsilon * 0.5).to(device)
    delta.requires_grad = True

    for step in range(steps):
        masked_delta = delta * spatial_mask
        x_adv = torch.clamp(x_orig + masked_delta, 0.0, 1.0)
        x_in = apply_eot(x_adv) if (cfg["use_eot"] and step % 2 == 0) else x_adv

        adv_112 = differentiable_warp_112(x_in, M_crop, device, 112)
        adv_emb = get_arcface_emb(adv_112)

        loss_id = F.cosine_similarity(adv_emb, orig_emb).mean()
        if target_emb is not None:
            loss_id = loss_id - 1.5 * F.cosine_similarity(adv_emb, target_emb).mean()

        loss_lpips = lpips_fn(x_adv * 2.0 - 1.0, x_orig * 2.0 - 1.0).mean() if cfg["lpips_w"] > 0 else 0.0
        loss_tv = total_variation_loss(masked_delta) if cfg["tv_w"] > 0 else 0.0

        total_loss = 4.0 * loss_id + cfg["lpips_w"] * loss_lpips + cfg["tv_w"] * loss_tv
        total_loss.backward()

        with torch.no_grad():
            delta.data = torch.clamp(delta.data - alpha * delta.grad.sign(), -epsilon, epsilon)
            delta.data = torch.clamp(x_orig + delta.data, 0.0, 1.0) - x_orig
            delta.grad.zero_()

    with torch.no_grad():
        final_tensor = torch.clamp(x_orig + delta.detach() * spatial_mask, 0.0, 1.0)
        final_112 = differentiable_warp_112(final_tensor, M_crop, device, 112)
        final_emb = get_arcface_emb(final_112)
        cos_surrogate = float(F.cosine_similarity(final_emb, orig_emb).item())

    final_crop = final_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    protected_rgb = img_rgb.copy()
    protected_rgb[y1:y2, x1:x2] = (final_crop * 255.0).astype(np.uint8)

    linf_255 = int(np.max(np.abs(protected_rgb.astype(np.int16) - img_rgb.astype(np.int16))))
    elapsed = time.perf_counter() - t0

    meta: dict[str, Any] = {
        "engine": "pytorch_arcface",
        "level": key,
        "face_found": True,
        "det_score": round(det_score, 4),
        "pose_warning": pose_warning,
        "linf_255": linf_255,
        "eps_255": eps_255,
        "runtime_s": round(elapsed, 4),
        "cos_surrogate": round(cos_surrogate, 4),
    }
    return protected_rgb, meta
