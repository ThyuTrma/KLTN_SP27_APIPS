## Model weights cần tải thủ công

Các file dưới đây **không được commit** (quy tắc nhóm: không commit weights/ảnh mặt thật).
Tải về và đặt vào `models/` theo đúng tên trước khi chạy smoke test.

| File | SHA-256 | Nguồn |
|---|---|---|
| `inswapper_128.onnx` | `e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af` | Bản ONNX chính thức của InsightFace (do thành viên TV4 tải về — ghi rõ URL gốc vào đây) |
| `buffalo_l/` (det_10g, w600k_r50, 1k3d68, 2d106det, genderage) | zip: `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f` | https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip — giải nén vào `~/.insightface/models/buffalo_l/` |

Kiểm tra hash sau khi tải:
```powershell
Get-FileHash models\inswapper_128.onnx -Algorithm SHA256
Get-FileHash $env:USERPROFILE\.insightface\models\buffalo_l.zip -Algorithm SHA256
```

## SimSwap local backend

Backend APIPS hỗ trợ SimSwap 224 chạy tại chỗ, không gửi ảnh tới API bên ngoài.
Nó dùng kiến trúc từ [repository SimSwap chính thức](https://github.com/neuralchen/SimSwap)
và yêu cầu các tệp sau, không được commit vào repository APIPS:

| Tệp | Dùng cho |
|---|---|
| `simswap_224.pth` | Trọng số generator 224 |
| `arcface_model.jit` | ArcFace TorchScript tạo identity embedding |
| `buffalo_l/` | Detector InsightFace, tải theo hướng dẫn phía trên |

Đặt source SimSwap ở một thư mục riêng và tải các checkpoint từ một nguồn bạn
đã xác minh. Một bản mirror trên Hugging Face có các tệp mang tên trên là
[`netrunner-exe/SimSwap-models`](https://huggingface.co/netrunner-exe/SimSwap-models),
nhưng model card không khai báo license riêng cho các weights; hãy kiểm tra
quyền sử dụng trước khi tải hoặc phân phối. Repository SimSwap chính thức nêu
license CC BY-NC 4.0 và giới hạn sử dụng học thuật/phi thương mại.

Ví dụ tải source upstream (không clone vào thư mục `models/` của APIPS):

```powershell
git clone https://github.com/neuralchen/SimSwap D:\models\SimSwap
```

Ví dụ khởi tạo adapter:

```python
from eval.swappers import SimSwapSwapper

swapper = SimSwapSwapper(
    backend_factory="eval.simswap_backend:create_backend",
    backend_kwargs={
        "repository_path": r"D:\models\SimSwap",
        "generator_checkpoint": r"D:\models\simswap_224.pth",
        "identity_checkpoint": r"D:\models\arcface_model.jit",
        "device": "cpu",  # Dùng "cuda" nếu PyTorch được cài bản hỗ trợ CUDA.
    },
)
result_rgb = swapper.swap(source_rgb, target_rgb)
```

Có thể cài PyTorch theo extra của dự án bằng `uv sync --extra simswap`. Backend
dùng CPU nếu PyTorch không có CUDA; inference CPU có thể chậm. Phiên bản này
dùng mặt lớn nhất trong mỗi ảnh, yêu cầu 5 landmarks, và feather-blend vùng
mặt; nó chưa nạp parser checkpoint tùy chọn của upstream để tạo mask semantic.
Extra `simswap` dùng bản PyTorch CPU theo cấu hình hiện tại của dự án. Nếu muốn
chạy generator trên CUDA, cần cài bản PyTorch CUDA phù hợp với máy sau đó và
chọn `"device": "cuda"`; backend sẽ báo lỗi thay vì âm thầm chuyển sang CPU
nếu CUDA được yêu cầu nhưng không khả dụng.
