"""Strict in-memory upload validation, EXIF stripping, and pluggable primary-face detection.

Privacy & security guarantees:
- Operates strictly on bytes / BytesIO in volatile memory (zero disk writes).
- Validates true file format via magic bytes (never trusts client file extensions).
- Enforces file-size (10 MB) and pixel-count (24 MP) ceilings.
- Applies EXIF orientation before stripping all EXIF and metadata on re-encoding.
- Verifies that the portrait contains exactly one clear primary face.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from app.config import MAX_LONG_SIDE, MAX_PIXELS, MAX_UPLOAD_BYTES, MIN_SHORT_SIDE

Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class UploadValidationError(Exception):
    """User-facing validation error with HTTP status code and friendly guidance."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


@dataclass(frozen=True)
class FaceDetectionSummary:
    """Result of checking how many clear faces appear in an uploaded portrait."""

    primary_face_count: int
    boxes: tuple[tuple[int, int, int, int], ...] = ()


class FaceDetector(Protocol):
    """Pluggable face detector interface (OpenCV Haar by default, InsightFace in real mode)."""

    def detect(self, img_rgb: np.ndarray) -> FaceDetectionSummary:
        """Return clear primary face boxes ``(x, y, w, h)`` detected in an RGB uint8 image."""


class OpenCVFaceDetector:
    """Lightweight built-in face detector supporting OpenCV 4 (Haar), OpenCV 5 (YuNet), and a zero-weight fallback.

    - On OpenCV 4.x: uses the bundled Haar frontal-face cascade.
    - On OpenCV 5.x when ``APIPS_YUNET_MODEL`` points to a YuNet ONNX file: uses ``cv2.FaceDetectorYN``.
    - Otherwise (offline mock mode without ONNX weights): uses a lightweight YCrCb skin-region
      portrait heuristic so the app starts cleanly with zero extra downloads, while still
      rejecting blank/non-portrait images (0 faces) and clearly separated multi-face portraits (>1 faces).
    """

    def __init__(self, yunet_model_path: str | None = None) -> None:
        self._cascade = None
        self._yunet = None
        self._yunet_path = yunet_model_path

        if yunet_model_path and hasattr(cv2, "FaceDetectorYN"):
            from pathlib import Path

            if Path(yunet_model_path).is_file():
                self._yunet = cv2.FaceDetectorYN.create(yunet_model_path, "", (320, 320), 0.65, 0.3, 50)

        if self._yunet is None and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            clf = cv2.CascadeClassifier(cascade_path)
            if not clf.empty():
                self._cascade = clf

    @staticmethod
    def _filter_primary(boxes: list[tuple[int, int, int, int]]) -> FaceDetectionSummary:
        if not boxes:
            return FaceDetectionSummary(primary_face_count=0, boxes=())
        max_area = max(max(1, bw * bh) for (_, _, bw, bh) in boxes)
        primary = tuple(b for b in boxes if (b[2] * b[3]) >= 0.28 * max_area)
        return FaceDetectionSummary(primary_face_count=len(primary), boxes=primary)

    def _detect_fallback(self, img_rgb: np.ndarray) -> FaceDetectionSummary:
        """Zero-weight YCrCb skin-region heuristic for OpenCV 5 mock mode without ONNX weights."""
        h, w = img_rgb.shape[:2]
        if float(np.std(img_rgb)) < 6.0:
            return FaceDetectionSummary(primary_face_count=0, boxes=())

        ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
        mask = cv2.inRange(ycrcb, np.array([30, 133, 77], dtype=np.uint8), np.array([255, 173, 127], dtype=np.uint8))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_area = max(400, int(0.015 * h * w))
        boxes: list[tuple[int, int, int, int]] = []
        for idx in range(1, num_labels):
            x, y, bw, bh, area = (int(v) for v in stats[idx])
            if area < min_area:
                continue
            aspect = bw / max(1, bh)
            if 0.35 <= aspect <= 2.2:
                boxes.append((x, y, bw, bh))
        return self._filter_primary(boxes)

    def detect(self, img_rgb: np.ndarray) -> FaceDetectionSummary:
        h, w = img_rgb.shape[:2]
        if self._yunet is not None:
            bgr = np.ascontiguousarray(img_rgb[:, :, ::-1])
            self._yunet.setInputSize((w, h))
            _, faces = self._yunet.detect(bgr)
            if faces is None or len(faces) == 0:
                return FaceDetectionSummary(primary_face_count=0, boxes=())
            boxes = [(int(f[0]), int(f[1]), int(f[2]), int(f[3])) for f in faces]
            return self._filter_primary(boxes)

        if self._cascade is not None:
            gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            gray = cv2.equalizeHist(gray)
            min_dim = max(36, int(min(h, w) * 0.08))
            raw = self._cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(min_dim, min_dim),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            boxes = [tuple(int(v) for v in b) for b in raw]
            return self._filter_primary(boxes)

        return self._detect_fallback(img_rgb)


class InsightFaceDetector:
    """Adapter for InsightFace SCRFD face detection when running with the real engine."""

    def __init__(self) -> None:
        self._app = None

    def _ensure_loaded(self):
        if self._app is not None:
            return self._app
        try:
            from insightface.app import FaceAnalysis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "InsightFace is not installed. Set APIPS_DETECTOR=opencv or install InsightFace."
            ) from exc
        app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        self._app = app
        return self._app

    def detect(self, img_rgb: np.ndarray) -> FaceDetectionSummary:
        app = self._ensure_loaded()
        bgr = np.ascontiguousarray(img_rgb[:, :, ::-1])
        faces = [f for f in app.get(bgr) if float(f.det_score) >= 0.5]
        if not faces:
            return FaceDetectionSummary(primary_face_count=0, boxes=())

        boxes = [
            (int(f.bbox[0]), int(f.bbox[1]), int(f.bbox[2] - f.bbox[0]), int(f.bbox[3] - f.bbox[1]))
            for f in faces
        ]
        max_area = max(max(1, bw * bh) for (_, _, bw, bh) in boxes)
        primary = tuple(b for b in boxes if (b[2] * b[3]) >= 0.25 * max_area)
        return FaceDetectionSummary(primary_face_count=len(primary), boxes=primary)


def build_face_detector(mode: str) -> FaceDetector:
    import os

    if mode == "opencv":
        return OpenCVFaceDetector(yunet_model_path=os.environ.get("APIPS_YUNET_MODEL") or None)
    if mode == "insightface":
        return InsightFaceDetector()
    raise ValueError(f"Unsupported detector mode: {mode!r}")


def sniff_image_format(raw_bytes: bytes) -> str | None:
    """Verify genuine JPEG or PNG magic bytes (ignores untrusted file extensions)."""
    if len(raw_bytes) < 8:
        return None
    if raw_bytes[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    return None


def count_exif_tags(raw_bytes: bytes) -> int:
    """Count EXIF tags in raw image bytes without touching disk."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_bytes)) as im:
                exif = im.getexif()
                return len(exif) if exif else 0
    except Exception:
        return 0


def read_exif_names(raw_bytes: bytes) -> list[str]:
    """Return tag names (never values) present in EXIF for safe auditing in tests."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            exif = im.getexif()
            if not exif:
                return []
            return [str(ExifTags.TAGS.get(k, k)) for k in exif.keys()]
    except Exception:
        return []


@dataclass(frozen=True)
class ValidatedPortrait:
    """Sanitized, orientation-corrected, metadata-free PNG bytes ready for protection."""

    clean_png_bytes: bytes
    width: int
    height: int
    exif_removed_count: int


def validate_and_prepare_portrait(
    raw_bytes: bytes,
    detector: FaceDetector,
    *,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> ValidatedPortrait:
    """Strictly validate an uploaded photo and confirm exactly one clear primary face."""
    if not raw_bytes:
        raise UploadValidationError(400, "empty_file", "Please choose a JPG or PNG photo before continuing.")

    if len(raw_bytes) > max_upload_bytes:
        limit_mb = max_upload_bytes // (1024 * 1024)
        raise UploadValidationError(
            413,
            "file_too_large",
            f"This photo is larger than {limit_mb} MB. Please choose a smaller JPG or PNG file.",
        )

    fmt = sniff_image_format(raw_bytes)
    if fmt is None:
        raise UploadValidationError(
            415,
            "unsupported_format",
            "This file does not appear to be a valid JPG or PNG image. Please upload a standard portrait photo.",
        )

    exif_count = count_exif_tags(raw_bytes)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_bytes), formats=[fmt]) as im:
                w, h = im.size
                if w * h > MAX_PIXELS:
                    raise UploadValidationError(
                        413,
                        "image_too_many_pixels",
                        "This image resolution is too large to process safely. Please resize it below 24 megapixels.",
                    )
                im.load()
                oriented = ImageOps.exif_transpose(im)
                rgb_im = oriented.convert("RGB")
    except UploadValidationError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise UploadValidationError(
            413,
            "image_too_many_pixels",
            "This image resolution is too large to process safely.",
        ) from exc
    except Exception as exc:
        raise UploadValidationError(
            415,
            "corrupt_image",
            "We could not read this photo. Try re-saving it as a JPG or PNG and uploading again.",
        ) from exc

    w, h = rgb_im.size
    if min(w, h) < MIN_SHORT_SIDE:
        raise UploadValidationError(
            422,
            "image_too_small",
            f"This photo is too small ({w}x{h} px). Please upload a clearer portrait at least {MIN_SHORT_SIDE} px wide.",
        )

    if max(w, h) > MAX_LONG_SIDE:
        scale = MAX_LONG_SIDE / float(max(w, h))
        rgb_im = rgb_im.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))),
            Image.Resampling.LANCZOS,
        )

    img_rgb = np.ascontiguousarray(np.asarray(rgb_im, dtype=np.uint8))

    # Verify exactly one clear primary face
    detection = detector.detect(img_rgb)
    if detection.primary_face_count == 0:
        raise UploadValidationError(
            422,
            "no_face_found",
            "We could not find a clear face in this photo. Please try a well-lit, front-facing portrait without heavy obstructions.",
        )
    if detection.primary_face_count > 1:
        raise UploadValidationError(
            422,
            "multiple_faces",
            f"We detected {detection.primary_face_count} clear faces in this photo. APIPS protects one person at a time — please crop the photo to a single portrait and try again.",
        )

    # Re-encode immediately to clean PNG bytes in RAM (zero EXIF / metadata)
    buf = io.BytesIO()
    Image.fromarray(img_rgb, mode="RGB").save(buf, format="PNG", compress_level=6)
    return ValidatedPortrait(
        clean_png_bytes=buf.getvalue(),
        width=int(img_rgb.shape[1]),
        height=int(img_rgb.shape[0]),
        exif_removed_count=exif_count,
    )
