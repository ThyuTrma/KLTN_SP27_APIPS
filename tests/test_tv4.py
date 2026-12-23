"""Real-model smoke tests for TV4 (inswapper_128 via InsightFace).

These tests exercise the actual ONNX models, not mocks. They are marked
smoke and skip automatically when the required assets are missing:

- buffalo_l weights:  ~/.insightface/models/buffalo_l  (downloaded on first
  run via insightface's official model zoo, or place the files manually)
- swapper weights:    models/inswapper_128.onnx
- sample portraits:   data/source.jpg and data/target.jpg (one clear face
  each; never committed - see .gitignore)

Run from the repository root:
    .\\.venv\\Scripts\\python.exe -m pytest tests\\test_tv4.py -v
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import eval.swappers as sw_module
from eval.swappers import InsightFaceSwapper, resolve_execution_providers

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_JPG = REPO_ROOT / "data" / "source.jpg"
TARGET_JPG = REPO_ROOT / "data" / "target.jpg"


def _insightface_available() -> bool:
    try:
        from insightface.model_zoo import get_model  # noqa: F401
    except ImportError:
        return False
    return True


def _buffalo_l_available() -> bool:
    from insightface.utils.storage import ensure_available

    try:
        ensure_available("models", "buffalo_l")
        return True
    except Exception:
        return False


def _build_swapper() -> InsightFaceSwapper:
    swapper = InsightFaceSwapper()
    return swapper.load()


pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(not _insightface_available(), reason="insightface not installed"),
    pytest.mark.skipif(not _buffalo_l_available(), reason="buffalo_l weights not available"),
]


def _load_rgb(path: Path) -> np.ndarray:
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        pytest.skip(f"missing sample image: {path.name} (place it in data/)")
    return np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


@pytest.fixture(scope="module")
def source_and_target() -> tuple[np.ndarray, np.ndarray]:
    source = _load_rgb(SOURCE_JPG)
    target = _load_rgb(TARGET_JPG)
    return source, target


def test_swap_real_pair_smoke(source_and_target: tuple[np.ndarray, np.ndarray]) -> None:
    """Full real-model swap: detect faces, swap identity, verify shape/dtype."""
    source, target = source_and_target
    swapper = _build_swapper()

    result = swapper.swap(source, target)

    assert result.shape == target.shape
    assert result.dtype == np.uint8
    assert result.flags["C_CONTIGUOUS"]
    changed = int(np.count_nonzero(np.any(result != target, axis=2)))
    assert changed > 0, "swapped output is identical to the target image"


def test_detector_finds_exactly_one_face_in_each_sample(
    source_and_target: tuple[np.ndarray, np.ndarray],
) -> None:
    """The sample portraits must each contain exactly one clear face at det_thresh=0.65."""
    source, target = source_and_target
    swapper = _build_swapper()

    for name, image in (("source.jpg", source), ("target.jpg", target)):
        faces = swapper._face_app.get(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        clear = [f for f in faces if float(f.det_score) >= swapper.det_thresh]
        assert len(clear) == 1, (
            f"{name}: expected exactly 1 face at det_thresh={swapper.det_thresh}, "
            f"got {len(clear)} (total raw detections: {len(faces)})"
        )


def test_provider_and_threshold_match_contract(
    source_and_target: tuple[np.ndarray, np.ndarray],
) -> None:
    """Active ONNX Runtime providers must be a valid fallback of the requested list.

    CUDA may be requested but silently unavailable (missing runtime DLLs);
    falling back to CPU is contract-compliant. Both sides are reported here
    so the actual execution provider is visible in test output.
    """
    source, target = source_and_target
    swapper = _build_swapper()

    requested = resolve_execution_providers()
    assert swapper.providers == requested

    for label, model_obj in (
        ("detector", swapper._face_app.det_model),
        ("inswapper_128", swapper._swapper),
    ):
        active = model_obj.session.get_providers()
        print(f"{label}: requested={requested} active={active}")
        assert set(active) <= set(requested), (
            f"{label}: active providers {active} not within requested {requested}"
        )
        assert "CPUExecutionProvider" in active, (
            f"{label}: CPU fallback missing from active providers {active}"
        )
