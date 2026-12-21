import numpy as np
import torch
import torch.nn.functional as F

def differentiable_warp_112(img_tensor: torch.Tensor, M_opencv: np.ndarray, device: torch.device, out_size: int = 112) -> torch.Tensor:
    _, _, H, W = img_tensor.shape
    M_3x3 = np.vstack([M_opencv, [0, 0, 1]])
    M_inv = np.linalg.inv(M_3x3)
    A = np.array([
        [2.0 / (W - 1), 0, -1],
        [0, 2.0 / (H - 1), -1],
        [0, 0, 1]
    ])
    B = np.array([
        [(out_size - 1) / 2.0, 0, (out_size - 1) / 2.0],
        [0, (out_size - 1) / 2.0, (out_size - 1) / 2.0],
        [0, 0, 1]
    ])
    theta = (A @ M_inv @ B)[:2, :]
    theta_tensor = torch.from_numpy(theta).float().unsqueeze(0).to(device)
    grid = F.affine_grid(theta_tensor, size=(1, 3, out_size, out_size), align_corners=True)
    return F.grid_sample(img_tensor, grid, mode='bilinear', padding_mode='border', align_corners=True)
