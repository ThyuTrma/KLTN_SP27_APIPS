import numpy as np
import torch
import torch.nn.functional as F

def apply_eot(img_tensor: torch.Tensor) -> torch.Tensor:
    _, _, H, W = img_tensor.shape
    scale = np.random.uniform(0.85, 1.0)
    nh, nw = max(32, int(H * scale)), max(32, int(W * scale))
    resized = F.interpolate(img_tensor, size=(nh, nw), mode='bilinear', align_corners=False)
    restored = F.interpolate(resized, size=(H, W), mode='bilinear', align_corners=False)
    jpeg_noise = torch.empty_like(restored).uniform_(-0.01, 0.01)
    return torch.clamp(restored + jpeg_noise, 0.0, 1.0)
