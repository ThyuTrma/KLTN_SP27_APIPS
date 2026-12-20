"""In-memory job queue, cancellation, automatic 10-minute TTL expiry, and per-IP rate limiting.

Privacy rules enforced here:
- All input and output image bytes live exclusively in volatile memory (RAM).
- Input image bytes are cleared as soon as processing finishes or is cancelled.
- Output image bytes are deleted from memory immediately once downloaded via ``consume_result()``.
- Any undownloaded job is automatically purged after ``ttl_seconds`` (default 10 minutes).
- Logs record only anonymized 8-char SHA-256 hashes of job IDs — never filenames, IPs, or image data.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from app.engine import JobCancelledError, Level, ProtectionEngine, ProtectResult

log = logging.getLogger("apips.jobs")

JobState = Literal["queued", "processing", "done", "cancelled", "failed"]


def anon_tag(job_id: str) -> str:
    """Return an anonymized short hash for safe logging (never log bearer job IDs directly)."""
    return hashlib.sha256(job_id.encode("ascii")).hexdigest()[:8]


class QueueBusyError(Exception):
    """Raised when the processing queue has reached capacity."""


class JobNotFoundError(Exception):
    """Raised when a job ID does not exist or has already expired / been deleted."""


class RateLimiter:
    """Thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(self, limit: int, window_seconds: int = 3600) -> None:
        self.limit = max(1, int(limit))
        self.window_seconds = max(1, int(window_seconds))
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check_and_record(self, key: str) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)``."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.limit:
                retry_after = max(1, int(q[0] + self.window_seconds - now) + 1)
                return False, retry_after
            q.append(now)
            # Prune stale keys occasionally to prevent unbounded RAM growth
            if len(self._hits) > 1024:
                stale = [k for k, vals in self._hits.items() if not vals or vals[-1] <= cutoff]
                for k in stale:
                    del self._hits[k]
            return True, 0


@dataclass
class JobRecord:
    """In-memory state of a single protection job."""

    job_id: str
    level: Level
    created_at: float
    updated_at: float
    expires_at: float
    status: JobState = "queued"
    progress: int = 0
    stage: str = "Waiting in queue"
    error_message: str | None = None
    exif_removed_count: int = 0
    # Ephemeral image buffers — wiped immediately after processing / download / cancel / expiry
    input_bytes: bytes | None = None
    result_bytes: bytes | None = None
    psnr: float | None = None
    ssim: float | None = None
    lpips: float | None = None
    runtime_seconds: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def wipe_buffers(self) -> None:
        self.input_bytes = None
        self.result_bytes = None


class JobManager:
    """Bounded worker pool + volatile RAM store for portrait protection jobs."""

    def __init__(
        self,
        engine: ProtectionEngine,
        *,
        max_concurrent: int = 1,
        max_queued: int = 3,
        ttl_seconds: int = 600,
    ) -> None:
        self.engine = engine
        self.max_concurrent = max(1, int(max_concurrent))
        self.max_queued = max(0, int(max_queued))
        self.ttl_seconds = max(10, int(ttl_seconds))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jobs: dict[str, JobRecord] = {}
        self._queue: deque[str] = deque()
        self._active_count: int = 0
        self._stop_event = threading.Event()
        self._workers: list[threading.Thread] = []
        self._reaper: threading.Thread | None = None

    def start(self) -> None:
        if self._workers:
            return
        self._stop_event.clear()
        for idx in range(self.max_concurrent):
            t = threading.Thread(target=self._worker_loop, name=f"apips-worker-{idx}", daemon=True)
            t.start()
            self._workers.append(t)
        self._reaper = threading.Thread(target=self._reaper_loop, name="apips-ttl-reaper", daemon=True)
        self._reaper.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            for job in self._jobs.values():
                job.cancel_event.set()
                job.wipe_buffers()
            self._jobs.clear()
            self._queue.clear()
            self._cond.notify_all()
        for t in self._workers:
            t.join(timeout=1.0)
        self._workers.clear()
        if self._reaper:
            self._reaper.join(timeout=1.0)
            self._reaper = None

    def capacity_snapshot(self) -> dict[str, int]:
        with self._lock:
            self._purge_expired_locked()
            return {
                "active_jobs": self._active_count,
                "queued_jobs": len(self._queue),
                "max_concurrent": self.max_concurrent,
                "max_queued": self.max_queued,
            }

    def submit(self, clean_png_bytes: bytes, level: Level, exif_removed_count: int = 0) -> dict:
        now = time.monotonic()
        with self._cond:
            self._purge_expired_locked(now)
            # When all workers are busy, allow up to max_queued waiting items
            if self._active_count >= self.max_concurrent and len(self._queue) >= self.max_queued:
                raise QueueBusyError(
                    "The protection service is currently busy with other portraits. Please try again in a moment."
                )
            job_id = secrets.token_urlsafe(18)
            record = JobRecord(
                job_id=job_id,
                level=level,
                created_at=now,
                updated_at=now,
                expires_at=now + self.ttl_seconds,
                status="queued",
                progress=5,
                stage="Waiting for an open processing slot",
                exif_removed_count=exif_removed_count,
                input_bytes=clean_png_bytes,
            )
            self._jobs[job_id] = record
            self._queue.append(job_id)
            position = len(self._queue)
            self._cond.notify()
            log.info("job=%s event=queued level=%s queue_pos=%d", anon_tag(job_id), level, position)
            return self._serialize_status_locked(record)

    def get_status(self, job_id: str) -> dict:
        with self._lock:
            self._purge_expired_locked()
            record = self._jobs.get(job_id)
            if record is None:
                raise JobNotFoundError("This protection job was not found or has already expired.")
            return self._serialize_status_locked(record)

    def cancel(self, job_id: str) -> dict:
        now = time.monotonic()
        with self._cond:
            self._purge_expired_locked(now)
            record = self._jobs.get(job_id)
            if record is None:
                raise JobNotFoundError("This protection job was not found or has already expired.")
            if record.status in ("queued", "processing"):
                record.cancel_event.set()
                record.status = "cancelled"
                record.stage = "Cancelled"
                record.updated_at = now
                record.wipe_buffers()
                try:
                    self._queue.remove(job_id)
                except ValueError:
                    pass
                log.info("job=%s event=cancelled", anon_tag(job_id))
            return self._serialize_status_locked(record)

    def consume_result(self, job_id: str) -> bytes:
        """Return protected PNG bytes and immediately delete the job from RAM."""
        with self._lock:
            self._purge_expired_locked()
            record = self._jobs.get(job_id)
            if record is None:
                raise JobNotFoundError("This protected photo has already been downloaded or expired.")
            if record.status != "done" or record.result_bytes is None:
                raise ValueError(f"Job is not ready for download (status={record.status}).")
            data = record.result_bytes
            record.wipe_buffers()
            del self._jobs[job_id]
            log.info("job=%s event=downloaded_and_purged", anon_tag(job_id))
            return data

    def _serialize_status_locked(self, record: JobRecord) -> dict:
        queue_position = 0
        if record.status == "queued":
            try:
                queue_position = list(self._queue).index(record.job_id) + 1
            except ValueError:
                queue_position = 0

        payload: dict = {
            "job_id": record.job_id,
            "status": record.status,
            "progress": record.progress,
            "stage": record.stage,
            "level": record.level,
            "queue_position": queue_position,
            "exif_removed_count": record.exif_removed_count,
        }
        if record.status == "done":
            payload["quality"] = {
                "psnr": record.psnr,
                "ssim": record.ssim,
                "lpips": record.lpips,
                "runtime_seconds": record.runtime_seconds,
            }
        if record.status == "failed" and record.error_message:
            payload["error"] = record.error_message
        return payload

    def _purge_expired_locked(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        expired_ids = [
            jid
            for jid, rec in self._jobs.items()
            if rec.expires_at <= now and rec.status != "processing"
        ]
        for jid in expired_ids:
            rec = self._jobs.pop(jid, None)
            if rec is not None:
                rec.wipe_buffers()
                try:
                    self._queue.remove(jid)
                except ValueError:
                    pass
                log.info("job=%s event=expired_and_purged", anon_tag(jid))

    def _reaper_loop(self) -> None:
        while not self._stop_event.wait(15.0):
            with self._lock:
                self._purge_expired_locked()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            job_id: str | None = None
            raw_input: bytes | None = None
            level: Level = "mid"
            cancel_event: threading.Event | None = None

            with self._cond:
                while not self._queue and not self._stop_event.is_set():
                    self._cond.wait(timeout=0.5)
                if self._stop_event.is_set():
                    break
                if not self._queue:
                    continue
                job_id = self._queue.popleft()
                rec = self._jobs.get(job_id)
                if rec is None or rec.cancel_event.is_set() or rec.input_bytes is None:
                    continue
                rec.status = "processing"
                rec.progress = 10
                rec.stage = "Starting protection in memory"
                rec.updated_at = time.monotonic()
                raw_input = rec.input_bytes
                # Drop reference from record immediately once handed to worker
                rec.input_bytes = None
                level = rec.level
                cancel_event = rec.cancel_event
                self._active_count += 1

            assert job_id is not None and raw_input is not None and cancel_event is not None

            def _on_progress(pct: int, msg: str, _jid: str = job_id) -> None:
                with self._lock:
                    r = self._jobs.get(_jid)
                    if r is not None and r.status == "processing":
                        r.progress = max(0, min(99, int(pct)))
                        r.stage = msg
                        r.updated_at = time.monotonic()

            try:
                result: ProtectResult = self.engine.protect(
                    raw_input,
                    level,
                    on_progress=_on_progress,
                    is_cancelled=cancel_event.is_set,
                )
            except JobCancelledError:
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r.status = "cancelled"
                        r.stage = "Cancelled"
                        r.wipe_buffers()
                        r.updated_at = time.monotonic()
            except Exception:
                log.exception("job=%s event=failed", anon_tag(job_id))
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r.status = "failed"
                        r.stage = "Failed"
                        r.error_message = "Protection could not be completed for this photo. Please try again."
                        r.wipe_buffers()
                        r.updated_at = time.monotonic()
            else:
                now = time.monotonic()
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is not None and not r.cancel_event.is_set():
                        r.status = "done"
                        r.progress = 100
                        r.stage = "Protected photo is ready"
                        r.result_bytes = result.protected_bytes
                        r.psnr = result.psnr
                        r.ssim = result.ssim
                        r.lpips = result.lpips
                        r.runtime_seconds = result.runtime_seconds
                        r.updated_at = now
                        r.expires_at = now + self.ttl_seconds
                        log.info("job=%s event=completed runtime_s=%.3f", anon_tag(job_id), result.runtime_seconds)
            finally:
                raw_input = None
                with self._cond:
                    self._active_count = max(0, self._active_count - 1)
                    self._cond.notify_all()
