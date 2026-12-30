from typing import Any

# Metadata hiển thị lên giao diện Web App (TV3)
PROTECTION_PRESETS: dict[str, dict[str, Any]] = {
    "low": {
        "label": "Low (Ưu tiên độ mịn ảnh)",
        "eps_255": 6.0,
        "steps": 70,
        "target_psnr": "≥ 38 dB",
        "target_ssim": "≥ 0.96",
        "target_lpips": "≤ 0.04",
        "target_psr": "≥ 75%",
        "description": "Nhiễu nhẹ, giữ chất lượng ảnh gần như nguyên bản; phù hợp ảnh cần độ sắc nét tối đa.",
    },
    "mid": {
        "label": "Mid (Cân bằng — Khuyên dùng)",
        "eps_255": 9.0,
        "steps": 100,
        "target_psnr": "≥ 35 dB",
        "target_ssim": "≥ 0.93",
        "target_lpips": "≤ 0.08",
        "target_psr": "≥ 90%",
        "description": "Cân bằng giữa thẩm mỹ tự nhiên và khả năng chống face-swap qua nén mạng xã hội.",
    },
    "high": {
        "label": "High (Bảo vệ tối đa)",
        "eps_255": 12.0,
        "steps": 130,
        "target_psnr": "≥ 32 dB",
        "target_ssim": "≥ 0.90",
        "target_lpips": "≤ 0.12",
        "target_psr": "≥ 98%",
        "description": "Tăng cường tối đa khả năng kháng nén mạnh, black-box SimSwap và tiền xử lý phục hồi ảnh.",
    },
    "pgd_plain": {
        "label": "PGD Plain (Ablation Baseline)",
        "eps_255": 9.0,
        "steps": 100,
        "target_psnr": "—",
        "target_ssim": "—",
        "target_lpips": "—",
        "target_psr": "Baseline",
        "description": "PGD thường không EoT, chỉ dùng cho nhánh thực nghiệm đối chứng (ablation).",
    },
}

# Siêu tham số thuật toán PyTorch PGD (TV2)
PROTECTION_CONFIGS: dict[str, dict[str, Any]] = {
    "low": {
        "epsilon": 6.0 / 255.0,
        "alpha": 0.6 / 255.0,
        "steps": 70,
        "use_eot": False,
        "use_vnull": True,
        "use_mask": True,
        "lpips_w": 0.9,
        "tv_w": 0.20,
    },
    "mid": {
        "epsilon": 9.0 / 255.0,
        "alpha": 0.9 / 255.0,
        "steps": 100,
        "use_eot": True,
        "use_vnull": True,
        "use_mask": True,
        "lpips_w": 0.5,
        "tv_w": 0.15,
    },
    "high": {
        "epsilon": 12.0 / 255.0,
        "alpha": 1.2 / 255.0,
        "steps": 130,
        "use_eot": True,
        "use_vnull": True,
        "use_mask": True,
        "lpips_w": 0.25,
        "tv_w": 0.10,
    },
    "pgd_plain": {
        "epsilon": 9.0 / 255.0,
        "alpha": 0.9 / 255.0,
        "steps": 100,
        "use_eot": False,
        "use_vnull": False,
        "use_mask": False,
        "lpips_w": 0.0,
        "tv_w": 0.0,
    },
}
