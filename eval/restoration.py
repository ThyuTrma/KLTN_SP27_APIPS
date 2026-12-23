"""GFPGAN face-restoration adapter for evaluation.

Public image contract:
    - Input/output images are RGB uint8 NumPy arrays (H, W, 3).
    - ``restore(image_rgb)`` returns an RGB uint8 image.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _validate_rgb(image: np.ndarray, name: str = "image_rgb") -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(
            f"{name} must be RGB uint8 with shape (H, W, 3); "
            f"got dtype={image.dtype}, shape={image.shape}"
        )


class GFPGANRestorer:
    """Lazy wrapper around ``gfpgan.GFPGANer``.

    Defaults keep the restored image at the input resolution: ``upscale=1``
    with composited (paste-back) output, so ``restore()`` returns an image
    with the same shape as its input. ``upscale`` controls the output scale
    when a larger image is explicitly requested.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        upscale: int = 1,
        arch: str = "clean",
        channel_multiplier: int = 2,
        bg_upsampler: Any | None = None,
        device: str | None = None,
        paste_back: bool = True,
        restorer: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.upscale = int(upscale)
        self.arch = arch
        self.channel_multiplier = int(channel_multiplier)
        self.bg_upsampler = bg_upsampler
        self.device = device
        self.paste_back = paste_back
        self._restorer = restorer

        if self.upscale < 1:
            raise ValueError("upscale must be >= 1")

    def load(self) -> "GFPGANRestorer":
        if self._restorer is None:
            try:
                from gfpgan import GFPGANer
            except ImportError as exc:
                raise ImportError(
                    "GFPGAN is required. Install GFPGAN and its dependencies."
                ) from exc

            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"GFPGAN checkpoint not found: {self.model_path}"
                )

            kwargs = {
                "model_path": str(self.model_path),
                "upscale": self.upscale,
                "arch": self.arch,
                "channel_multiplier": self.channel_multiplier,
                "bg_upsampler": self.bg_upsampler,
            }
            if self.device is not None:
                kwargs["device"] = self.device
            self._restorer = GFPGANer(**kwargs)
        return self

    def restore(self, image_rgb: np.ndarray) -> np.ndarray:
        _validate_rgb(image_rgb)
        self.load()

        # GFPGANer expects BGR input and returns BGR output.
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        _, _, restored_bgr = self._restorer.enhance(
            image_bgr,
            has_aligned=False,
            only_center_face=False,
            paste_back=self.paste_back,
        )

        if restored_bgr is None:
            raise RuntimeError(
                "GFPGAN did not return a composited image. "
                "Use paste_back=True for this wrapper's full-image output."
            )

        restored_bgr = np.asarray(restored_bgr)
        if restored_bgr.ndim != 3 or restored_bgr.shape[2] != 3:
            raise RuntimeError("GFPGAN returned an unexpected image format")
        if restored_bgr.dtype != np.uint8:
            if np.issubdtype(restored_bgr.dtype, np.floating):
                restored_bgr = np.where(
                    np.max(restored_bgr) <= 1.0,
                    restored_bgr * 255.0,
                    restored_bgr,
                )
                restored_bgr = np.clip(restored_bgr, 0, 255).astype(np.uint8)
            else:
                restored_bgr = np.clip(restored_bgr, 0, 255).astype(np.uint8)

        restored_rgb = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
        _validate_rgb(restored_rgb, "GFPGAN result")
        return np.ascontiguousarray(restored_rgb)

    def __call__(self, image_rgb: np.ndarray) -> np.ndarray:
        return self.restore(image_rgb)


GFPGANWrapper = GFPGANRestorer
