# APIPS — Adversarial Perturbation-based Image Protection System

Hệ thống bảo vệ ảnh chân dung bằng nhiễu đối kháng chống Deepfake Face-Swap *(Khóa luận Tốt nghiệp — Nhóm G2, FPT University HCMC)*.

---

## Cấu trúc thư mục

### 1. `engine/` — Lõi tạo nhiễu đối kháng PyTorch + ArcFace (`w600k_r50`) *(TV2 phụ trách)*
* **Hàm chuẩn:** Hỗ trợ đầy đủ 4 chế độ cấu hình qua hàm `protect_image(img_rgb, level="mid", seed=0)`:
  * `low` (`eps = 4.5/255`, 60 bước): Ưu tiên độ mịn tối đa của ảnh gốc.
  * `mid` (`eps = 6.5/255`, 90 bước, bật EoT): Cân bằng giữa độ tự nhiên và khả năng kháng nén mạng xã hội.
  * `high` (`eps = 8.5/255`, 120 bước, bật EoT): Bảo vệ tối đa trước các bộ ghép mặt và tiền xử lý ảnh.
  * `pgd_plain` (`eps = 6.5/255`, 90 bước, tắt EoT/LPIPS/`v_null`): Nhánh đối chứng chuẩn phục vụ Ablation Study.
* **Kỹ thuật tích hợp:**
  * Expectation over Transformation (EoT) chống resize/nén JPEG.
  * Orthogonal Null Vector (`v_null`), Spatial/Texture Masking (tập trung nhiễu vùng da, làm mờ viền) và tối ưu thị giác LPIPS + Total Variation.
* **Tiền xử lý & Cảnh báo:** Tự động giới hạn cạnh dài ảnh đầu vào `<= 1024 px` để chống tràn VRAM và cảnh báo góc nghiêng khuôn mặt (`pose_warning`) từ 5 điểm landmarks.

### 2. `baselines/` — Các nhánh đối chứng khoa học *(TV2 phụ trách)*
* `pgd_plain.py`: Wrapper chạy độc lập thuật toán PGD cơ bản không EoT.
* `fawkes_colab/fawkes_baseline.ipynb`: Notebook chạy độc lập thuật toán Fawkes v1.0 trên Google Colab (sử dụng bản binary lưu trữ từ Internet Archive để khắc phục việc máy chủ UChicago ngừng hoạt động, hỗ trợ chạy hàng loạt có checkpoint/resume).

### 3. `eval/` — Đánh giá chất lượng *(TV3 phụ trách)*
* `metrics.py`: Bộ đo chỉ số chất lượng ảnh.
* `transforms.py`: Các phép biến đổi ảnh phục vụ kiểm thử độ bền vững.

### 4. `web/` — Ứng dụng Web động
* Xây dựng bằng **FastAPI + Vanilla HTML/CSS/JS** (Home, Protect, Results).
* Xử lý 100% trong RAM, tự động xóa sạch EXIF, hỗ trợ hàng đợi job + rate-limit, đọc CSV kết quả *(xem chi tiết tại `web/README.md`)*.

### 5. `tests/` — Kiểm thử tự động
* Chứa các kịch bản kiểm thử cho phần `metrics` & `transforms`.

---

## Cài đặt & Chạy ứng dụng Web

1. **Di chuyển vào thư mục dự án và cài đặt thư viện:**
   ```bash
   cd D:\KLTN_IA\APIPS
   uv sync --extra dev
   ```

2. **Khởi chạy máy chủ Web:**
   ```bash
   cd D:\KLTN_IA\APIPS\web
   ..\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --no-access-log
   ```

3. **Truy cập ứng dụng:** Mở trình duyệt tại địa chỉ `http://127.0.0.1:8000`.

> **Lưu ý:** Ở lần chạy đầu tiên với lõi AI thật, hệ thống sẽ tự động tải trọng số `buffalo_l` / `w600k_r50` và `LPIPS` về thư mục cache.
