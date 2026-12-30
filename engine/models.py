import os
import shutil
import onnx
import torch
import torch.nn.functional as F
from onnx2torch import convert
from insightface.app import FaceAnalysis

_orig_torch_load = torch.load
def _safe_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _safe_torch_load

import lpips

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ctx_id = 0 if torch.cuda.is_available() else -1

face_app = FaceAnalysis(name='buffalo_l')
face_app.prepare(ctx_id=ctx_id, det_size=(640, 640), det_thresh=0.65)

src_onnx = os.path.expanduser('~/.insightface/models/buffalo_l/w600k_r50.onnx')
local_onnx = os.path.join(os.path.dirname(__file__), 'w600k_r50.onnx')
if not os.path.exists(local_onnx):
    shutil.copy(src_onnx, local_onnx)

onnx_model = onnx.load(str(local_onnx))
arcface_model = convert(onnx_model).eval().to(device)
for p in arcface_model.parameters():
    p.requires_grad = False

lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
for p in lpips_fn.parameters():
    p.requires_grad = False

def get_arcface_emb(img_112: torch.Tensor) -> torch.Tensor:
    img_bgr = img_112[:, [2, 1, 0], :, :]
    return F.normalize(arcface_model((img_bgr - 0.5) / 0.5), p=2, dim=1)
