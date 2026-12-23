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
