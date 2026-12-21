import torch
import torch.nn.functional as F

def compute_spatial_mask(x_orig: torch.Tensor, device: torch.device) -> torch.Tensor:
    gray = x_orig.mean(dim=1, keepdim=True)
    local_mean = F.avg_pool2d(gray, kernel_size=9, stride=1, padding=4)
    local_var = torch.sqrt(F.avg_pool2d((gray - local_mean) ** 2, kernel_size=9, stride=1, padding=4) + 1e-6)
    texture_mask = torch.clamp(local_var / 0.035, 0.40, 1.0)

    _, _, fh, fw = x_orig.shape
    border_mask = torch.ones((1, 1, fh, fw), device=device)
    bh, bw = int(fh * 0.08), int(fw * 0.08)
    border_mask = F.pad(border_mask[:, :, bh:fh-bh, bw:fw-bw], (bw, bw, bh, bh), mode='constant', value=0)
    border_mask = F.avg_pool2d(border_mask, kernel_size=21, stride=1, padding=10)
    return texture_mask * border_mask

def generate_orthogonal_null(orig_emb: torch.Tensor) -> torch.Tensor:
    rand_vec = torch.randn_like(orig_emb)
    ortho_vec = rand_vec - (rand_vec * orig_emb).sum(dim=1, keepdim=True) * orig_emb
    return F.normalize(ortho_vec, p=2, dim=1)

def total_variation_loss(masked_delta: torch.Tensor) -> torch.Tensor:
    tv_h = torch.mean(torch.abs(masked_delta[:, :, :, :-1] - masked_delta[:, :, :, 1:]))
    tv_w = torch.mean(torch.abs(masked_delta[:, :, :-1, :] - masked_delta[:, :, 1:, :]))
    return tv_h + tv_w
