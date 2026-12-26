"""Focused tests for the local SimSwap inference backend."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from eval.simswap_backend import SimSwapBackend


def test_simswap_backend_reports_missing_upstream_source(tmp_path):
    backend = SimSwapBackend(
        repository_path=tmp_path / "SimSwap",
        generator_checkpoint=tmp_path / "simswap_224.pth",
        identity_checkpoint=tmp_path / "arcface_model.jit",
    )

    with pytest.raises(FileNotFoundError, match="official SimSwap checkout"):
        backend.load()


def test_simswap_backend_pastes_face_with_soft_mask():
    target = np.zeros((224, 224, 3), dtype=np.uint8)
    swapped = np.full_like(target, 255)
    affine = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)

    result = SimSwapBackend._paste_back(target, swapped, affine)

    assert result.shape == target.shape
    assert result.dtype == np.uint8
    assert result.flags["C_CONTIGUOUS"]
    assert np.all(result[112, 112] > 0)
    assert np.all(result[0, 0] == 0)


def test_simswap_backend_normalizes_identity_before_generator():
    torch = pytest.importorskip("torch")
    affine = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)

    class FaceApp:
        def get(self, image_bgr):
            return [
                SimpleNamespace(
                    bbox=np.array([0, 0, 224, 224], dtype=np.float32),
                    kps=np.array(
                        [[80, 90], [144, 90], [112, 120], [88, 155], [136, 155]],
                        dtype=np.float32,
                    ),
                )
            ]

    class IdentityEncoder(torch.nn.Module):
        def forward(self, image):
            return torch.ones((image.shape[0], 512), device=image.device)

    class WhiteGenerator(torch.nn.Module):
        def forward(self, target, identity):
            norm = torch.linalg.vector_norm(identity, dim=1)
            assert torch.allclose(norm, torch.ones_like(norm))
            return torch.ones_like(target)

    backend = SimSwapBackend(
        repository_path="unused",
        generator_checkpoint="unused",
        identity_checkpoint="unused",
    )
    backend._torch = torch
    backend._device = torch.device("cpu")
    backend._generator = WhiteGenerator()
    backend._identity_encoder = IdentityEncoder()
    backend._face_app = FaceApp()
    backend._aligner = SimpleNamespace(
        estimate_norm=lambda landmarks, size, mode: (affine, 0)
    )

    result = backend.swap(
        np.full((224, 224, 3), 64, dtype=np.uint8),
        np.zeros((224, 224, 3), dtype=np.uint8),
    )

    assert result.shape == (224, 224, 3)
    assert result.dtype == np.uint8
    assert np.all(result[112, 112] == 255)
    assert np.all(result[0, 0] == 0)
