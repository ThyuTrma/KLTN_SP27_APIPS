"""Runtime configuration for the APIPS web application.

A single environment variable ``APIPS_ENGINE`` switches between the mock engine
(default, for local UI testing) and the real PyTorch / ArcFace engine:
    APIPS_ENGINE=mock   -> MockProtectionEngine
    APIPS_ENGINE=real   -> RealProtectionEngine (connects to the external PyTorch module)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

WEB_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = (WEB_ROOT.parent / "results" / "benchmark.csv").resolve()

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB strict ceiling
MAX_PIXELS = 24_000_000  # 24 MP anti decompression-bomb ceiling
MAX_LONG_SIDE = 1024  # Safe upper bound for 8 GB VRAM GPU
MIN_SHORT_SIDE = 64


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    # Single switch between mock and real protection engine: "mock" | "real"
    engine_mode: str = "mock"
    # Face detector mode: "opencv" (built-in lightweight) | "insightface" | "none" (test only)
    detector_mode: str = "opencv"
    # Delay per mock progress stage (seconds); set low in tests, ~0.7s in local demo
    mock_step_delay_s: float = 0.65

    # Concurrency, queue, and memory retention limits
    max_concurrent_jobs: int = 1
    max_queued_jobs: int = 3
    job_ttl_seconds: int = 600  # 10 minutes automatic expiry

    # Per-IP sliding-window rate limit
    rate_limit_per_hour: int = 15
    rate_limit_window_seconds: int = 3600

    # Upload limits
    max_upload_bytes: int = MAX_UPLOAD_BYTES

    # Results CSV path (shows clearly marked placeholders if absent)
    results_csv_path: Path = DEFAULT_CSV_PATH

    # Allowed CORS origins (same-origin works automatically; comma-separated list for extra origins)
    cors_origins: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_env(cls) -> Settings:
        engine_mode = os.environ.get("APIPS_ENGINE", "mock").strip().lower()
        if engine_mode not in {"mock", "real"}:
            raise ValueError(f"APIPS_ENGINE must be 'mock' or 'real', got {engine_mode!r}")

        default_detector = "insightface" if engine_mode == "real" else "opencv"
        detector_mode = os.environ.get("APIPS_DETECTOR", default_detector).strip().lower()

        raw_csv = os.environ.get("APIPS_RESULTS_CSV", "").strip()
        csv_path = Path(raw_csv).expanduser().resolve() if raw_csv else DEFAULT_CSV_PATH

        raw_origins = os.environ.get("APIPS_CORS_ORIGINS", "")
        origins = tuple(o.strip().rstrip("/") for o in raw_origins.split(",") if o.strip())

        return cls(
            engine_mode=engine_mode,
            detector_mode=detector_mode,
            mock_step_delay_s=float(os.environ.get("APIPS_MOCK_STEP_DELAY", "0.65")),
            max_concurrent_jobs=max(1, int(os.environ.get("APIPS_MAX_CONCURRENT", "1"))),
            max_queued_jobs=max(0, int(os.environ.get("APIPS_MAX_QUEUE", "3"))),
            job_ttl_seconds=max(30, int(os.environ.get("APIPS_JOB_TTL_S", "600"))),
            rate_limit_per_hour=max(1, int(os.environ.get("APIPS_RATE_LIMIT_PER_HOUR", "15"))),
            results_csv_path=csv_path,
            cors_origins=origins,
        )
