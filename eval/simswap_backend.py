"""Local inference backend for the official SimSwap 224 architecture."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import numpy as np

from eval.swappers import (
    _build_face_analysis,
    _largest_face,
    _validate_rgb,
    resolve_execution_providers,
)

logger = logging.getLogger(__name__)


class SimSwapBackend:
    """Run SimSwap locally using its upstream architecture and local checkpoints.

    The upstream SimSwap repository is loaded from ``repository_path`` instead
    of being copied into APIPS. The model checkpoints are never downloaded by
    this backend.
    """

    crop_size = 224

    def __init__(
        self,
        *,
        repository_path: str | Path,
        generator_checkpoint: str | Path,
        identity_checkpoint: str | Path,
        detector_name: str = "buffalo_l",
        providers: list[str] | None = None,
        device: str | None = None,
    ) -> None:
        self.repository_path = Path(repository_path).expanduser()
        self.generator_checkpoint = Path(generator_checkpoint).expanduser()
        self.identity_checkpoint = Path(identity_checkpoint).expanduser()
        self.detector_name = detector_name
        self.providers = resolve_execution_providers(providers)
        self.device_name = device

        self._torch: Any | None = None
        self._device: Any | None = None
        self._generator: Any | None = None
        self._identity_encoder: Any | None = None
        self._face_app: Any | None = None
        self._aligner: ModuleType | None = None

    @staticmethod
    def _load_module(module_name: str, module_path: Path) -> ModuleType:
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load SimSwap module: {module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _check_files(self) -> tuple[Path, Path]:
        expected_modules = (
            self.repository_path / "models" / "fs_networks.py",
            self.repository_path
            / "insightface_func"
            / "utils"
            / "face_align_ffhqandnewarc.py",
        )
        missing_modules = [path for path in expected_modules if not path.is_file()]
        if missing_modules:
            missing = ", ".join(str(path) for path in missing_modules)
            raise FileNotFoundError(
                "SimSwap source files not found. Set repository_path to the "
                f"official SimSwap checkout; missing: {missing}"
            )

        for label, path in (
            ("generator checkpoint", self.generator_checkpoint),
            ("ArcFace TorchScript checkpoint", self.identity_checkpoint),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"SimSwap {label} not found: {path}")
        return expected_modules

    @staticmethod
    def _generator_state_dict(torch: Any, checkpoint_path: Path) -> dict[str, Any]:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(checkpoint, dict):
            raise TypeError(
                "SimSwap generator checkpoint must contain a state dictionary"
            )

        for key in ("state_dict", "netG", "generator"):
            nested = checkpoint.get(key)
            if isinstance(nested, dict):
                checkpoint = nested
                break

        if any(not isinstance(key, str) for key in checkpoint):
            raise TypeError("SimSwap generator checkpoint keys must be strings")
        if checkpoint and all(key.startswith("module.") for key in checkpoint):
            checkpoint = {
                key.removeprefix("module."): value
                for key, value in checkpoint.items()
            }
        if not checkpoint or not all(
            isinstance(value, torch.Tensor) for value in checkpoint.values()
        ):
            raise TypeError(
                "SimSwap generator checkpoint must be a raw or wrapped tensor "
                "state dictionary"
            )
        return checkpoint

    def load(self) -> "SimSwapBackend":
        if self._generator is not None:
            return self

        fs_networks_path, aligner_path = self._check_files()
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for SimSwap. Install it with "
                "`uv sync --extra simswap`."
            ) from exc

        device = torch.device(
            self.device_name
            or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"SimSwap device {device} was requested, but CUDA is unavailable"
            )

        fs_networks = self._load_module(
            "_apips_simswap_fs_networks", fs_networks_path
        )
        aligner = self._load_module("_apips_simswap_face_align", aligner_path)

        generator = fs_networks.Generator_Adain_Upsample(
            input_nc=3,
            output_nc=3,
            latent_size=512,
            n_blocks=9,
            deep=False,
        )
        state_dict = self._generator_state_dict(torch, self.generator_checkpoint)
        generator.load_state_dict(state_dict, strict=True)
        generator.to(device).eval()

        identity_encoder = torch.jit.load(
            str(self.identity_checkpoint),
            map_location=device,
        ).eval()

        face_app = _build_face_analysis(self.detector_name, self.providers)
        ctx_id = 0 if "CUDAExecutionProvider" in self.providers else -1
        face_app.prepare(ctx_id=ctx_id, det_size=(640, 640), det_thresh=0.6)

        self._torch = torch
        self._device = device
        self._generator = generator
        self._identity_encoder = identity_encoder
        self._face_app = face_app
        self._aligner = aligner
        logger.info(
            "SimSwap 224 ready: device=%s requested_providers=%s",
            device,
            self.providers,
        )
        return self

    def _align_face(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        faces = self._face_app.get(image_bgr)
        face = _largest_face(faces)
        landmarks = getattr(face, "kps", None)
        if landmarks is None or np.asarray(landmarks).shape != (5, 2):
            raise ValueError("SimSwap requires five facial landmarks for alignment")

        affine, _ = self._aligner.estimate_norm(
            np.asarray(landmarks, dtype=np.float32),
            self.crop_size,
            mode="None",
        )
        aligned_bgr = cv2.warpAffine(
            image_bgr,
            affine,
            (self.crop_size, self.crop_size),
            borderValue=0.0,
        )
        return aligned_bgr, affine

    def _image_tensor(self, aligned_bgr: np.ndarray, *, normalize: bool) -> Any:
        torch = self._torch
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        tensor = (
            torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
            .unsqueeze(0)
            .to(self._device)
            .float()
            .div(255.0)
        )
        if normalize:
            mean = torch.tensor(
                (0.485, 0.456, 0.406), device=self._device
            ).view(1, 3, 1, 1)
            std = torch.tensor(
                (0.229, 0.224, 0.225), device=self._device
            ).view(1, 3, 1, 1)
            tensor = (tensor - mean) / std
        return tensor

    @staticmethod
    def _soft_face_mask() -> np.ndarray:
        mask = np.zeros(
            (SimSwapBackend.crop_size, SimSwapBackend.crop_size),
            dtype=np.float32,
        )
        cv2.ellipse(
            mask,
            (SimSwapBackend.crop_size // 2, int(SimSwapBackend.crop_size * 0.53)),
            (int(SimSwapBackend.crop_size * 0.39), int(SimSwapBackend.crop_size * 0.45)),
            0,
            0,
            360,
            1.0,
            thickness=-1,
        )
        return cv2.GaussianBlur(mask, (0, 0), sigmaX=5.0)

    @classmethod
    def _paste_back(
        cls,
        target_rgb: np.ndarray,
        swapped_crop_rgb: np.ndarray,
        affine: np.ndarray,
    ) -> np.ndarray:
        height, width = target_rgb.shape[:2]
        inverse = cv2.invertAffineTransform(affine)
        swapped_full = cv2.warpAffine(
            swapped_crop_rgb,
            inverse,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        mask_full = cv2.warpAffine(
            cls._soft_face_mask(),
            inverse,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        alpha = np.clip(mask_full, 0.0, 1.0)[..., None]
        result = target_rgb.astype(np.float32) * (1.0 - alpha)
        result += swapped_full.astype(np.float32) * alpha
        return np.ascontiguousarray(np.rint(np.clip(result, 0, 255)).astype(np.uint8))

    def swap(self, source_rgb: np.ndarray, target_rgb: np.ndarray) -> np.ndarray:
        _validate_rgb(source_rgb, "source_rgb")
        _validate_rgb(target_rgb, "target_rgb")
        self.load()

        source_crop, _ = self._align_face(source_rgb)
        target_crop, target_affine = self._align_face(target_rgb)
        source_tensor = self._image_tensor(source_crop, normalize=True)
        target_tensor = self._image_tensor(target_crop, normalize=False)

        torch = self._torch
        with torch.inference_mode():
            source_112 = torch.nn.functional.interpolate(
                source_tensor,
                size=(112, 112),
            )
            identity = self._identity_encoder(source_112)
            if (
                not isinstance(identity, torch.Tensor)
                or identity.ndim != 2
                or identity.shape[0] != 1
                or identity.numel() != 512
            ):
                raise ValueError(
                    "SimSwap ArcFace checkpoint must return one "
                    "512-dimensional embedding"
                )
            identity = torch.nn.functional.normalize(
                identity.reshape(1, 512),
                p=2,
                dim=1,
            )
            swapped = self._generator(target_tensor, identity)

        if (
            not isinstance(swapped, torch.Tensor)
            or tuple(swapped.shape) != (1, 3, self.crop_size, self.crop_size)
        ):
            raise ValueError("SimSwap generator returned an unexpected output shape")
        if not torch.isfinite(swapped).all().item():
            raise ValueError("SimSwap generator returned non-finite values")

        swapped_crop_rgb = (
            swapped[0]
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        result = self._paste_back(target_rgb, swapped_crop_rgb, target_affine)
        _validate_rgb(result, "SimSwap result")
        if result.shape != target_rgb.shape:
            raise ValueError(
                "SimSwap backend must return an image with the target shape; "
                f"got {result.shape}, expected {target_rgb.shape}"
            )
        return result


def create_backend(
    *,
    repository_path: str | Path,
    generator_checkpoint: str | Path,
    identity_checkpoint: str | Path,
    detector_name: str = "buffalo_l",
    providers: list[str] | None = None,
    device: str | None = None,
) -> SimSwapBackend:
    """Factory for ``SimSwapSwapper(backend_factory=...)``."""
    return SimSwapBackend(
        repository_path=repository_path,
        generator_checkpoint=generator_checkpoint,
        identity_checkpoint=identity_checkpoint,
        detector_name=detector_name,
        providers=providers,
        device=device,
    )
