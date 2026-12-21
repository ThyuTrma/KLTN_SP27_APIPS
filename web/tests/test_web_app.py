"""Automated tests for APIPS dynamic web app: upload validation, job lifecycle, EXIF removal, rate limit, CSV loader."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.engine import MockProtectionEngine
from app.main import create_app
from app.validation import FaceDetectionSummary, count_exif_tags, read_exif_names, sniff_image_format


class _StubFaceDetector:
    """Deterministic face detector for unit tests (controls 0, 1, or >1 face counts)."""

    def __init__(self, count: int = 1) -> None:
        self.count = count

    def detect(self, img_rgb: np.ndarray) -> FaceDetectionSummary:
        boxes = tuple((10 + i * 20, 10, 40, 40) for i in range(self.count))
        return FaceDetectionSummary(primary_face_count=self.count, boxes=boxes)


def _make_portrait_jpeg_with_exif(width: int = 160, height: int = 160) -> bytes:
    rng = np.random.default_rng(123)
    arr = rng.integers(40, 215, size=(height, width, 3), dtype=np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    exif = im.getexif()
    exif[271] = "PrivatePhoneMake"
    exif[272] = "PrivatePhoneModel"
    exif[305] = "PrivateGPSApp"
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    return buf.getvalue()


def _make_client(
    tmp_path: Path,
    *,
    face_count: int = 1,
    step_delay: float = 0.02,
    rate_limit: int = 20,
    max_concurrent: int = 1,
    max_queued: int = 3,
    csv_path: Path | None = None,
) -> TestClient:
    settings = Settings(
        engine_mode="mock",
        mock_step_delay_s=step_delay,
        max_concurrent_jobs=max_concurrent,
        max_queued_jobs=max_queued,
        job_ttl_seconds=600,
        rate_limit_per_hour=rate_limit,
        results_csv_path=csv_path or (tmp_path / "missing_benchmark.csv"),
    )
    app = create_app(
        settings,
        engine=MockProtectionEngine(step_delay_s=step_delay),
        detector=_StubFaceDetector(count=face_count),
    )
    return TestClient(app)


# ----------------------------------------------------------------------------- Pages & Security Headers


def test_pages_render_with_security_headers(tmp_path: Path):
    with _make_client(tmp_path) as client:
        for path in ("/", "/protect", "/results"):
            res = client.get(path)
            assert res.status_code == 200
            assert "text/html" in res.headers["content-type"]
            assert res.headers["x-content-type-options"] == "nosniff"
            assert res.headers["x-frame-options"] == "DENY"
            assert res.headers["referrer-policy"] == "no-referrer"
            assert "content-security-policy" in res.headers


# ----------------------------------------------------------------------------- Upload Validation


def test_rejects_fake_image_disguised_with_jpg_extension(tmp_path: Path):
    with _make_client(tmp_path) as client:
        res = client.post(
            "/api/protect",
            files={"photo": ("innocent.jpg", b"<html>not an image</html>", "image/jpeg")},
            data={"level": "mid"},
        )
        assert res.status_code == 415
        assert res.json()["code"] == "unsupported_format"


def test_rejects_oversized_upload(tmp_path: Path):
    settings = Settings(
        engine_mode="mock",
        mock_step_delay_s=0.01,
        max_upload_bytes=1024,  # tiny 1 KB limit for fast test
        results_csv_path=tmp_path / "missing.csv",
    )
    app = create_app(settings, engine=MockProtectionEngine(0.01), detector=_StubFaceDetector(1))
    with TestClient(app) as client:
        payload = _make_portrait_jpeg_with_exif()
        assert len(payload) > 1024
        res = client.post(
            "/api/protect",
            files={"photo": ("big.jpg", payload, "image/jpeg")},
            data={"level": "mid"},
        )
        assert res.status_code == 413
        assert res.json()["code"] == "file_too_large"


def test_rejects_zero_faces_and_multiple_faces_with_friendly_messages(tmp_path: Path):
    payload = _make_portrait_jpeg_with_exif()

    with _make_client(tmp_path, face_count=0) as client:
        res = client.post(
            "/api/protect",
            files={"photo": ("landscape.jpg", payload, "image/jpeg")},
            data={"level": "low"},
        )
        assert res.status_code == 422
        assert res.json()["code"] == "no_face_found"

    with _make_client(tmp_path, face_count=2) as client:
        res = client.post(
            "/api/protect",
            files={"photo": ("group.jpg", payload, "image/jpeg")},
            data={"level": "high"},
        )
        assert res.status_code == 422
        assert res.json()["code"] == "multiple_faces"


# ----------------------------------------------------------------------------- Job Lifecycle & EXIF Removal


def test_full_job_lifecycle_strips_exif_and_purges_after_download(tmp_path: Path):
    raw_jpg = _make_portrait_jpeg_with_exif()
    assert count_exif_tags(raw_jpg) >= 3
    assert "Make" in read_exif_names(raw_jpg)

    with _make_client(tmp_path, face_count=1, step_delay=0.02) as client:
        create_res = client.post(
            "/api/protect",
            files={"photo": ("selfie.jpg", raw_jpg, "image/jpeg")},
            data={"level": "mid"},
        )
        assert create_res.status_code == 202
        job_id = create_res.json()["job_id"]
        assert create_res.json()["exif_removed_count"] >= 3

        # Poll until done
        status = None
        for _ in range(50):
            poll_res = client.get(f"/api/jobs/{job_id}")
            assert poll_res.status_code == 200
            status = poll_res.json()
            if status["status"] == "done":
                break
            time.sleep(0.03)

        assert status is not None and status["status"] == "done"
        assert status["quality"]["psnr"] > 25.0
        assert 0.8 <= status["quality"]["ssim"] <= 1.0

        # Download protected PNG
        dl_res = client.get(f"/api/jobs/{job_id}/result")
        assert dl_res.status_code == 200
        assert dl_res.headers["content-type"] == "image/png"
        assert sniff_image_format(dl_res.content) == "PNG"

        # Verify EXIF is 100% removed
        assert count_exif_tags(dl_res.content) == 0
        assert read_exif_names(dl_res.content) == []

        # Verify job data was immediately deleted from server memory after download
        second_dl = client.get(f"/api/jobs/{job_id}/result")
        assert second_dl.status_code == 404
        after_poll = client.get(f"/api/jobs/{job_id}")
        assert after_poll.status_code == 404


def test_cancel_running_job(tmp_path: Path):
    raw_jpg = _make_portrait_jpeg_with_exif()
    with _make_client(tmp_path, face_count=1, step_delay=0.35) as client:
        create_res = client.post(
            "/api/protect",
            files={"photo": ("portrait.jpg", raw_jpg, "image/jpeg")},
            data={"level": "high"},
        )
        assert create_res.status_code == 202
        job_id = create_res.json()["job_id"]

        cancel_res = client.delete(f"/api/jobs/{job_id}")
        assert cancel_res.status_code == 200
        assert cancel_res.json()["status"] == "cancelled"

        # Result cannot be downloaded for a cancelled job
        dl_res = client.get(f"/api/jobs/{job_id}/result")
        assert dl_res.status_code in (404, 409)


def test_rate_limiting_returns_429(tmp_path: Path):
    raw_jpg = _make_portrait_jpeg_with_exif()
    with _make_client(tmp_path, face_count=1, step_delay=0.01, rate_limit=2) as client:
        for _ in range(2):
            r = client.post(
                "/api/protect",
                files={"photo": ("p.jpg", raw_jpg, "image/jpeg")},
                data={"level": "low"},
            )
            assert r.status_code == 202
        blocked = client.post(
            "/api/protect",
            files={"photo": ("p.jpg", raw_jpg, "image/jpeg")},
            data={"level": "low"},
        )
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers


# ----------------------------------------------------------------------------- CSV Results Loader


def test_results_endpoint_missing_csv_returns_placeholders_not_invented_numbers(tmp_path: Path):
    with _make_client(tmp_path, csv_path=tmp_path / "does_not_exist.csv") as client:
        res = client.get("/api/results")
        assert res.status_code == 200
        data = res.json()
        assert data["available"] is False
        assert data["row_count"] == 0
        for row in data["summary_rows"]:
            assert row["psnr"] is None
            assert row["psr_whitebox"] is None


def test_results_endpoint_parses_real_csv(tmp_path: Path):
    csv_file = tmp_path / "benchmark.csv"
    csv_file.write_text(
        "pair_id,method,level,condition,swapper,psnr,ssim,lpips,cos_prot_swap,protected,runtime_s\n"
        "p1,fawkes,,clean,inswapper,35.2,0.93,0.08,0.42,0,12.5\n"
        "p1,pgd_plain,,clean,inswapper,34.1,0.91,0.09,0.12,1,2.1\n"
        "p1,apips,mid,clean,inswapper,38.4,0.96,0.03,0.05,1,4.8\n"
        "p1,apips,mid,jpeg75,inswapper,38.4,0.96,0.03,0.08,1,4.8\n",
        encoding="utf-8",
    )
    with _make_client(tmp_path, csv_path=csv_file) as client:
        res = client.get("/api/results")
        assert res.status_code == 200
        data = res.json()
        assert data["available"] is True
        assert data["row_count"] == 4
        apips_row = next(r for r in data["summary_rows"] if r["method"] == "APIPS (Mid)")
        assert apips_row["psnr"] == pytest.approx(38.4)
        assert apips_row["psr_whitebox"] == pytest.approx(100.0)
        apips_rob = next(r for r in data["robustness_rows"] if r["method"] == "APIPS (Mid)")
        assert apips_rob["conditions"]["jpeg"] == pytest.approx(100.0)


def test_real_yunet_rejects_cat_and_accepts_single_human():
    from skimage import data

    from app.validation import OpenCVFaceDetector

    det = OpenCVFaceDetector()
    cat = np.ascontiguousarray(data.cat())
    human = np.ascontiguousarray(data.astronaut())
    two_humans = np.concatenate([human, human], axis=1)

    assert det.detect(cat).primary_face_count == 0
    assert det.detect(human).primary_face_count == 1
    assert det.detect(two_humans).primary_face_count == 2
