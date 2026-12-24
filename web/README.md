# APIPS Dynamic Web Application

Full-stack dynamic website for **APIPS** (*Adversarial Perturbation-based Image Protection System*), built by a capstone team at FPT University, Ho Chi Minh City.

- **Backend:** Python 3.10+, FastAPI, Uvicorn (in-memory job queue, per-IP rate limiting, strict upload validation, EXIF stripping, CSV results reader).
- **Frontend:** Plain HTML, CSS, and minimal vanilla JavaScript served by the same FastAPI process (single-command launch, zero heavy JS framework).
- **No database & no user accounts:** Uploaded and protected portraits stay strictly in volatile RAM and are wiped immediately after download or automatically after 10 minutes.

## Project Structure

```text
web/
├── app/
│   ├── config.py           # Environment settings (single APIPS_ENGINE=mock|real switch)
│   ├── engine.py           # ProtectionEngine protocol, ProtectResult, MockProtectionEngine, RealProtectionEngine
│   ├── validation.py       # Magic-byte check, 10 MB / 24 MP guard, EXIF strip, pluggable FaceDetector
│   ├── jobs.py             # In-memory JobManager, cancellation, 10-min TTL reaper, per-IP RateLimiter
│   ├── results_loader.py   # Reads evaluation CSV (returns [TBD] placeholders if absent)
│   └── main.py             # FastAPI app, security headers, CORS, API & static routes
├── static/
│   ├── index.html          # Home page
│   ├── protect.html        # Interactive protection tool (upload, poll, compare slider, download)
│   ├── results.html        # CSV-backed evaluation tables & inline SVG bar charts
│   ├── css/styles.css      # Midnight Vault design system (DESIGN.md: Cocoa Black, Deep Plum, Mint Keyhole, Iris)
│   ├── js/                 # nav.js, protect.js, results.js
│   └── assets/             # logo.svg, favicon.svg, replaceable SVG illustrations
├── data/
│   └── benchmark.csv.example
├── tests/
│   └── test_web_app.py     # Upload validation, job lifecycle, cancellation, EXIF removal, rate limit, CSV reader
├── requirements.txt
└── README.md
```

## 1. Install & Run Locally (Mock Mode)

Using `uv` from the repository root (`D:\KLTN_IA\APIPS`):

```powershell
cd D:\KLTN_IA\APIPS
uv sync --extra dev
cd D:\KLTN_IA\APIPS\web
..\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Or standalone with `pip` inside `D:\KLTN_IA\APIPS\web`:

```powershell
cd D:\KLTN_IA\APIPS\web
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open **http://127.0.0.1:8000** in your browser (`/` Home, `/protect` Tool, `/results` Evaluation).

> **Note:** `--no-access-log` keeps Uvicorn from logging client IPs or request metadata to stdout, aligning with APIPS's zero-identifier logging policy.

## 2. Run Automated Tests

```powershell
cd D:\KLTN_IA\APIPS\web
..\.venv\Scripts\pytest.exe -v
```

## 3. Switch from Mock Engine to the Real Engine

A single environment variable controls the engine:

| Variable | Default | Purpose |
|---|---|---|
| `APIPS_ENGINE` | `mock` | Set to `real` to load `engine/real_cloaker.py` (`protect(image_bytes, level) -> ProtectResult`) |
| `APIPS_DETECTOR` | `opencv` (in mock) / `insightface` (in real) | Switch between bundled OpenCV YuNet ONNX face detector and InsightFace SCRFD |
| `APIPS_RESULTS_CSV` | `../results/benchmark.csv` | Path to your completed evaluation CSV (copy `data/benchmark.csv.example` as a header reference) |
| `APIPS_MAX_CONCURRENT` | `1` | Simultaneous GPU protection workers |
| `APIPS_MAX_QUEUE` | `3` | Maximum waiting jobs before returning HTTP 503 (busy) |
| `APIPS_RATE_LIMIT_PER_HOUR` | `15` | Per-IP hourly request cap |
| `APIPS_JOB_TTL_S` | `600` | Automatic memory expiry (seconds; default 10 minutes) |
| `APIPS_CORS_ORIGINS` | *(empty)* | Optional comma-separated extra allowed origins |

Example (PowerShell):

```powershell
$env:APIPS_ENGINE="real"
$env:APIPS_DETECTOR="insightface"
$env:APIPS_RESULTS_CSV="D:\KLTN_IA\APIPS\results\benchmark.csv"
uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

## 4. Deployment Notes & GPU Requirements

### What Needs a GPU (and What Does Not)
- **Needs an NVIDIA CUDA GPU (8 GB+ VRAM recommended):** The real PyTorch + ArcFace (InsightFace) iterative PGD + EoT protection engine (`APIPS_ENGINE=real`). On an 8 GB VRAM GPU (e.g., RTX 3060 / T4), protecting one portrait takes ~3–10 seconds; on CPU alone it takes ~45–120 seconds.
- **Does NOT need a GPU:** The FastAPI web server, HTML/CSS/JS frontend, CSV results loader, EXIF stripping, and mock mode run smoothly on any standard CPU instance with 1–2 GB RAM.
- Always keep `APIPS_MAX_CONCURRENT=1` on a single 8 GB GPU so concurrent PyTorch runs never cause CUDA Out-of-Memory errors; extra users automatically see a calm queue status message.

### Simple Option for Hosting the Capstone Demo
1. **Self-hosted GPU PC / Lab Machine + Cloudflare Tunnel (Recommended for capstone defense):**
   - Run `uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log` on your team's NVIDIA 8 GB VRAM PC (or a private GPU cloud VM / Hugging Face Spaces T4 / Kaggle GPU session).
   - Expose it over HTTPS with zero router setup via `cloudflared tunnel --url http://127.0.0.1:8000`.
   - Set `--workers 1` in Uvicorn because the job queue, TTL store, and rate limiter live strictly in process memory.
2. **Managed Cloud Alternative (if you want an always-on public URL):**
   - **Hugging Face Spaces (Docker SDK, Nvidia T4 small)** or **Render / Railway (CPU for mock preview, GPU instance for real engine)** running `uvicorn app.main:app --host 0.0.0.0 --port 7860 --workers 1 --no-access-log`.
