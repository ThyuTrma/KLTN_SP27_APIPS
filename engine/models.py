import os
import shutil
import onnx
import torch
import torch.nn.functional as F
import lpips
from onnx2torch import convert
from insightface.app import FaceAnalysis

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ctx_id = 0 if torch.cuda.is_available() else -1

# 1. Khởi tạo bộ phát hiện khuôn mặt InsightFace
face_app = FaceAnalysis(name='buffalo_l')
face_app.prepare(ctx_id=ctx_id, det_size=(640, 640))

# 2. Nạp ArcFace w600k_r50 và chuyển sang PyTorch (tránh lỗi khóa file tạm Windows)
src_onnx = os.path.expanduser('~/.insightface/models/buffalo_l/w600k_r50.onnx')
local_onnx = os.path.join(os.path.dirname(__file__), 'w600k_r50.onnx')
if not os.path.exists(local_onnx):
    shutil.copy(src_onnx, local_onnx)

onnx_model = onnx.load(str(local_onnx))
arcface_model = convert(onnx_model).eval().to(device)
for p in arcface_model.parameters():
    p.requires_grad = False

# 3. Nạp LPIPS đo độ mịn thị giác
lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
for p in lpips_fn.parameters():
    p.requires_grad = False

def get_arcface_emb(img_112: torch.Tensor) -> torch.Tensor:
    return F.normalize(arcface_model((img_112 - 0.5) / 0.5), p=2, dim=1)
