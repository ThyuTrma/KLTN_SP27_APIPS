"""Face-swapping adapters for evaluation.

Public image contract:
    - Input/output images are RGB uint8 NumPy arrays (H, W, 3).
    - ``swap(source_rgb, target_rgb)`` returns a new RGB uint8 image.

InsightFace inswapper_128 is supported directly. SimSwap is exposed through a
small backend adapter because SimSwap checkpoints are tied to the repository
and configuration used to train or distribute them. A local 224-pixel backend
for the official SimSwap architecture is available in ``eval.simswap_backend``.
"""
from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from onnxruntime import get_available_providers

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INSWAPPER_PATH = REPO_ROOT / "models" / "inswapper_128.onnx"


def _validate_rgb(image: np.ndarray, name: str) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(
            f"{name} must be RGB uint8 with shape (H, W, 3); "
            f"got dtype={image.dtype}, shape={image.shape}"
        )


def _largest_face(faces: list[Any]) -> Any:
    if not faces:
        raise ValueError("No face detected in image")
    return max(
        faces,
        key=lambda face: float(
            max(0.0, face.bbox[2] - face.bbox[0])
            * max(0.0, face.bbox[3] - face.bbox[1])
        ),
    )


def resolve_execution_providers(providers: list[str] | None = None) -> list[str]:
    """Pick the best available ONNX Runtime execution providers.

    Prefers CUDA when onnxruntime exposes it, always keeping the CPU provider
    as fallback. An explicit ``providers`` list is honored unchanged.
    """
    if providers:
        return list(providers)
    available = get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _build_face_analysis(name: str, providers: list[str]) -> Any:
    from insightface.app import FaceAnalysis

    return FaceAnalysis(name=name, providers=providers)


def _active_providers(session: Any) -> list[str] | None:
    getter = getattr(session, "get_providers", None)
    if getter is None:
        return None
    try:
        return list(getter())
    except Exception:
        return None


class InsightFaceSwapper:
    """Wrapper around InsightFace's ``inswapper_128.onnx`` model.

    ``source_rgb`` supplies the identity; ``target_rgb`` supplies the face and
    scene to be modified. By default, the largest face is selected in each.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        providers: list[str] | None = None,
        det_size: tuple[int, int] = (640, 640),
        det_thresh: float = 0.65,
        ctx_id: int | None = None,
        face_app: Any | None = None,
        swapper: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_INSWAPPER_PATH
        self.providers = resolve_execution_providers(providers)
        self.det_size = det_size
        self.det_thresh = float(det_thresh)
        if ctx_id is None:
            ctx_id = 0 if self.providers[0] == "CUDAExecutionProvider" else -1
        self.ctx_id = int(ctx_id)
        self._face_app = face_app
        self._swapper = swapper

    def load(self) -> "InsightFaceSwapper":
        """Load detector and ONNX swapper lazily."""
        if self._face_app is None or self._swapper is None:
            try:
                from insightface.model_zoo import get_model
            except ImportError as exc:
                raise ImportError(
                    "InsightFace is required. Install insightface and onnxruntime "
                    "(or onnxruntime-gpu for GPU execution)."
                ) from exc

            if self._face_app is None:
                app = _build_face_analysis("buffalo_l", self.providers)
                app.prepare(
                    ctx_id=self.ctx_id,
                    det_size=self.det_size,
                    det_thresh=self.det_thresh,
                )
                self._face_app = app
                logger.info(
                    "insightface detector ready: ctx_id=%d det_thresh=%.2f "
                    "det_size=%s requested_providers=%s active_providers=%s",
                    self.ctx_id,
                    self.det_thresh,
                    self.det_size,
                    self.providers,
                    _active_providers(getattr(self._face_app.det_model, "session", None)),
                )

            if self._swapper is None:
                if not self.model_path.is_file():
                    raise FileNotFoundError(
                        f"inswapper model not found: {self.model_path}"
                    )
                self._swapper = get_model(
                    str(self.model_path),
                    providers=self.providers,
                )
                logger.info(
                    "inswapper_128 ready: requested_providers=%s active_providers=%s",
                    self.providers,
                    _active_providers(getattr(self._swapper, "session", None)),
                )

            # Surface a clear warning when the requested accelerator could not
            # actually be activated (e.g. missing CUDA runtime DLLs -> ORT
            # silently falls back to CPU).
            for label, model_obj in (
                ("detector", self._face_app.det_model),
                ("inswapper_128", self._swapper),
            ):
                active = _active_providers(getattr(model_obj, "session", None))
                if active and self.providers and active[0] != self.providers[0]:
                    logger.warning(
                        "%s: requested %s but active %s "
                        "(missing CUDA runtime DLLs or incompatible driver)",
                        label,
                        self.providers[0],
                        active[0],
                    )
        return self

    def _detect(self, image_rgb: np.ndarray) -> Any:
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        faces = self._face_app.get(image_bgr)
        return _largest_face(faces)

    def swap(
        self,
        source_rgb: np.ndarray,
        target_rgb: np.ndarray,
        *,
        source_face: Any | None = None,
        target_face: Any | None = None,
    ) -> np.ndarray:
        """Transfer source identity onto the largest target face."""
        _validate_rgb(source_rgb, "source_rgb")
        _validate_rgb(target_rgb, "target_rgb")
        self.load()

        source_face = source_face or self._detect(source_rgb)
        target_face = target_face or self._detect(target_rgb)

        target_bgr = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2BGR)
        result_bgr = self._swapper.get(
            target_bgr,
            target_face,
            source_face,
            paste_back=True,
        )
        if result_bgr is None:
            raise RuntimeError("InsightFace inswapper returned no image")
        result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
        _validate_rgb(result_rgb, "InsightFace result")
        if result_rgb.shape != target_rgb.shape:
            raise ValueError(
                "InsightFace backend must return an image with the target shape; "
                f"got {result_rgb.shape}, expected {target_rgb.shape}"
            )
        return np.ascontiguousarray(result_rgb)

    def __call__(self, source_rgb: np.ndarray, target_rgb: np.ndarray) -> np.ndarray:
        return self.swap(source_rgb, target_rgb)


class SimSwapSwapper:
    """Adapter for a SimSwap inference backend.

    SimSwap does not have one stable Python/checkpoint-loading API across
    forks. Supply either:
      1. ``backend``: an object exposing ``swap(source_rgb, target_rgb)`` or
         a callable with that signature; or
      2. ``backend_factory``: ``"package.module:factory"``. The factory is
         called with ``backend_kwargs`` and must return such an object.

    The backend owns SimSwap-specific face alignment, model construction,
    checkpoint loading, and post-processing. This class validates the shared
    RGB uint8 contract and validates the returned image.
    """

    def __init__(
        self,
        *,
        backend: Any | None = None,
        backend_factory: str | None = None,
        backend_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if backend is None and not backend_factory:
            raise ValueError(
                "Provide backend or backend_factory. SimSwap loading depends "
                "on the specific SimSwap repository/checkpoint."
            )
        self.backend = backend
        self.backend_factory = backend_factory
        self.backend_kwargs = dict(backend_kwargs or {})

    def load(self) -> "SimSwapSwapper":
        if self.backend is None:
            module_name, separator, attr_name = self.backend_factory.partition(":")
            if not separator:
                raise ValueError(
                    "backend_factory must use 'package.module:factory' format"
                )
            module = importlib.import_module(module_name)
            factory = getattr(module, attr_name)
            self.backend = factory(**self.backend_kwargs)
            if hasattr(self.backend, "load"):
                loaded = self.backend.load()
                if loaded is not None:
                    self.backend = loaded
        return self

    def swap(
        self, source_rgb: np.ndarray, target_rgb: np.ndarray
    ) -> np.ndarray:
        _validate_rgb(source_rgb, "source_rgb")
        _validate_rgb(target_rgb, "target_rgb")
        self.load()

        if hasattr(self.backend, "swap"):
            result = self.backend.swap(source_rgb, target_rgb)
        elif callable(self.backend):
            result = self.backend(source_rgb, target_rgb)
        else:
            raise TypeError(
                "SimSwap backend must be callable or expose swap(source_rgb, target_rgb)"
            )

        _validate_rgb(result, "SimSwap result")
        if result.shape != target_rgb.shape:
            raise ValueError(
                "SimSwap backend must return an image with the target shape; "
                f"got {result.shape}, expected {target_rgb.shape}"
            )
        return np.ascontiguousarray(result)

    def __call__(self, source_rgb: np.ndarray, target_rgb: np.ndarray) -> np.ndarray:
        return self.swap(source_rgb, target_rgb)


# Short alias for code that wants a generic InsightFace adapter name.
InSwapper128 = InsightFaceSwapper