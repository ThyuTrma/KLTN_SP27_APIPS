# APIPS — Adversarial Perturbation-based Image Protection System

Hệ thống bảo vệ ảnh chân dung bằng nhiễu đối kháng chống Deepfake Face-Swap (Khóa luận Tốt nghiệp — Nhóm G2, FPT University HCMC).

## Cấu trúc thư mục
- `engine/` — Lõi tạo nhiễu PyTorch + ArcFace (TV2 phụ trách).
- `eval/` — Bộ đo chỉ số chất lượng ảnh (`metrics.py`) và biến đổi ảnh (`transforms.py`) (TV3 phụ trách).
- `web/` — Ứng dụng web động đầy đủ bằng **FastAPI + Vanilla HTML/CSS/JS** (Home, Protect, Results), xử lý 100% trong RAM, xóa sạch EXIF, hàng đợi job + rate-limit, đọc CSV kết quả (xem chi tiết tại [web/README.md](web/README.md)).
- `tests/` — Kiểm thử cho phần metrics & transforms.

## Chạy nhanh ứng dụng web (Mock Mode)

```powershell
cd D:\KLTN_IA\APIPS
uv sync --extra dev
cd D:\KLTN_IA\APIPS\web
..\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Mở trình duyệt tại **http://127.0.0.1:8000**.
