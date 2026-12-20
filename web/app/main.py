"""FastAPI application serving both the APIPS API and static vanilla HTML/CSS/JS pages.

Run locally from D:\\KLTN_IA\\APIPS\\web:
    uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import ipaddress
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.formparsers import MultiPartParser

from app.config import Settings, WEB_ROOT
from app.engine import VALID_LEVELS, Level, ProtectionEngine, build_engine
from app.jobs import JobManager, JobNotFoundError, QueueBusyError, RateLimiter
from app.results_loader import load_evaluation_results
from app.validation import (
    FaceDetector,
    UploadValidationError,
    build_face_detector,
    validate_and_prepare_portrait,
)

# Keep uploaded photos strictly in volatile memory (never spool <= 10 MB uploads to disk)
MultiPartParser.spool_max_size = 12 * 1024 * 1024

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("apips.api")

STATIC_DIR = WEB_ROOT / "static"


def _rate_limit_key(request: Request) -> str:
    """Derive a privacy-conscious rate-limit key from the direct peer IP (IPv6 /64 normalized)."""
    peer = request.client.host if request.client else "unknown"
    try:
        ip = ipaddress.ip_address(peer)
        if isinstance(ip, ipaddress.IPv6Address):
            if ip.ipv4_mapped is not None:
                return str(ip.ipv4_mapped)
            return str(ipaddress.ip_network((ip, 64), strict=False))
        return str(ip)
    except ValueError:
        return "unknown"


def create_app(
    settings: Settings | None = None,
    *,
    engine: ProtectionEngine | None = None,
    detector: FaceDetector | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    chosen_engine = engine or build_engine(cfg.engine_mode, mock_step_delay_s=cfg.mock_step_delay_s)
    chosen_detector = detector or build_face_detector(cfg.detector_mode)

    jobs = JobManager(
        chosen_engine,
        max_concurrent=cfg.max_concurrent_jobs,
        max_queued=cfg.max_queued_jobs,
        ttl_seconds=cfg.job_ttl_seconds,
    )
    limiter = RateLimiter(cfg.rate_limit_per_hour, cfg.rate_limit_window_seconds)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        jobs.start()
        log.info("apips_started engine=%s detector=%s", chosen_engine.name, cfg.detector_mode)
        try:
            yield
        finally:
            jobs.stop()
            log.info("apips_stopped")

    app = FastAPI(
        title="APIPS — Adversarial Perturbation-based Image Protection System",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    if cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cfg.cors_origins),
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type"],
            allow_credentials=False,
        )

    @app.middleware("http")
    async def security_headers_middleware(request: Request, call_next):
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "img-src 'self' blob: data:; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "script-src 'self'; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "base-uri 'self';"
        )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    # ------------------------------------------------------------------------- API routes

    @app.get("/api/health")
    async def health():
        cap = jobs.capacity_snapshot()
        return {
            "status": "ok",
            "engine": chosen_engine.name,
            "max_upload_mb": cfg.max_upload_bytes // (1024 * 1024),
            "job_ttl_seconds": cfg.job_ttl_seconds,
            **cap,
        }

    @app.post("/api/protect", status_code=202)
    async def create_protection_job(
        request: Request,
        photo: Annotated[UploadFile, File(...)],
        level: Annotated[str, Form()] = "mid",
    ):
        # 1. Per-IP rate limit check (before reading upload body)
        allowed, retry_after = limiter.check_and_record(_rate_limit_key(request))
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "code": "rate_limited",
                    "detail": (
                        f"You have reached the hourly limit ({cfg.rate_limit_per_hour} photos per hour). "
                        f"Please wait about {max(1, retry_after // 60)} minute(s) and try again."
                    ),
                },
                headers={"Retry-After": str(retry_after)},
            )

        # 2. Validate requested protection level
        chosen_level = level.strip().lower()
        if chosen_level not in VALID_LEVELS:
            raise HTTPException(
                status_code=422,
                detail="Please choose a valid protection level: Low, Mid, or High.",
            )

        # 3. Read upload in bounded chunks in RAM (never write to disk, never log filename)
        chunks: list[bytes] = []
        total = 0
        limit = cfg.max_upload_bytes
        while True:
            chunk = await photo.read(256 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                await photo.close()
                return JSONResponse(
                    status_code=413,
                    content={
                        "code": "file_too_large",
                        "detail": f"This photo is larger than {limit // (1024 * 1024)} MB. Please choose a smaller JPG or PNG file.",
                    },
                )
            chunks.append(chunk)
        await photo.close()
        raw_bytes = b"".join(chunks)
        del chunks

        # 4. Strict magic-byte, resolution, EXIF strip, and single-face validation in threadpool
        try:
            validated = await run_in_threadpool(
                validate_and_prepare_portrait,
                raw_bytes,
                chosen_detector,
                max_upload_bytes=limit,
            )
        except UploadValidationError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"code": exc.code, "detail": exc.message},
            )
        finally:
            raw_bytes = b""

        # 5. Enqueue protection job in volatile RAM
        try:
            typed_level: Level = chosen_level  # type: ignore[assignment]
            status = jobs.submit(
                validated.clean_png_bytes,
                level=typed_level,
                exif_removed_count=validated.exif_removed_count,
            )
        except QueueBusyError as exc:
            return JSONResponse(
                status_code=503,
                content={"code": "queue_busy", "detail": str(exc)},
                headers={"Retry-After": "10"},
            )

        return status

    @app.get("/api/jobs/{job_id}")
    async def poll_job_status(job_id: str):
        try:
            return jobs.get_status(job_id)
        except JobNotFoundError as exc:
            return JSONResponse(status_code=404, content={"code": "not_found", "detail": str(exc)})

    @app.get("/api/jobs/{job_id}/result")
    async def fetch_job_result(job_id: str):
        """Return protected PNG bytes and immediately purge the job from server memory."""
        try:
            png_bytes = jobs.consume_result(job_id)
        except JobNotFoundError as exc:
            return JSONResponse(status_code=404, content={"code": "not_found", "detail": str(exc)})
        except ValueError as exc:
            return JSONResponse(status_code=409, content={"code": "not_ready", "detail": str(exc)})

        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "Content-Disposition": 'attachment; filename="apips-protected.png"',
                "Cache-Control": "no-store",
            },
        )

    @app.delete("/api/jobs/{job_id}")
    async def cancel_job(job_id: str):
        try:
            return jobs.cancel(job_id)
        except JobNotFoundError as exc:
            return JSONResponse(status_code=404, content={"code": "not_found", "detail": str(exc)})

    @app.get("/api/results")
    async def get_evaluation_results():
        return await run_in_threadpool(load_evaluation_results, cfg.results_csv_path)

    # ------------------------------------------------------------------------- Static pages & assets

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _page(filename: str) -> FileResponse:
        path: Path = STATIC_DIR / filename
        return FileResponse(path, media_type="text/html; charset=utf-8")

    @app.get("/", include_in_schema=False)
    async def home_page():
        return _page("index.html")

    @app.get("/protect", include_in_schema=False)
    async def protect_page():
        return _page("protect.html")

    @app.get("/results", include_in_schema=False)
    async def results_page():
        return _page("results.html")

    return app


app = create_app()
