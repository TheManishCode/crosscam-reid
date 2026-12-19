"""Loading a real backbone without trusting whatever file is lying around.

A checkpoint is the one input that can silently poison everything downstream: a truncated download, a file from a
different model, weights trained for a different input size. Torch will load all three without complaint, and the
resulting embeddings still look like embeddings. So the checkpoint is described - a hash, a dimension, an input size -
and every one of those is checked before the model is used.

The preprocessing lives here rather than inside the model because it is the most common source of a quiet mismatch: a
network trained on ImageNet-normalised inputs fed [0, 1] patches produces confident nonsense.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "Checkpoint",
    "CheckpointMismatch",
    "TorchScriptBackbone",
    "preprocess",
    "sha256_of",
]

FloatArray = NDArray[np.float64]
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
_IMAGENET_STD = np.array([0.229, 0.224, 0.225])


class CheckpointMismatch(RuntimeError):
    """The file on disk is not the model this process was configured for."""


@dataclass(frozen=True)
class Checkpoint:
    """What a checkpoint must be for this process to serve it."""

    path: Path
    sha256: str
    dimension: int
    input_size: tuple[int, int] = (256, 128)


def sha256_of(path: Path, *, chunk: int = 1 << 20) -> str:
    """The file's digest, read in chunks so a multi-gigabyte checkpoint does not have to fit in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def preprocess(patches: FloatArray, *, size: tuple[int, int] = (256, 128)) -> FloatArray:
    """Turn (n, h, w, 3) patches in [0, 1] into (n, 3, size, size) tensors shaped the way a backbone expects.

    The resize is nearest-neighbour on purpose: it is the one interpolant with no implementation differences across
    libraries, so a preprocessing mismatch shows up as a test failure rather than as a half-point of accuracy nobody can
    explain.
    """
    if patches.ndim != 4 or patches.shape[-1] != 3:
        raise ValueError("patches must be shaped (n, h, w, 3)")
    if not np.isfinite(patches).all():
        raise ValueError("patches contain NaN or infinity")
    height, width = size
    n, h, w, _ = patches.shape
    rows = np.minimum((np.arange(height) * h // height), h - 1)
    columns = np.minimum((np.arange(width) * w // width), w - 1)
    resized: FloatArray = patches[:, rows][:, :, columns]
    normalised: FloatArray = (resized - _IMAGENET_MEAN) / _IMAGENET_STD
    batch: FloatArray = np.transpose(normalised, (0, 3, 1, 2))
    return batch


class TorchScriptBackbone:
    """A torchscript module behind the embedder protocol, with its checkpoint verified first."""

    def __init__(self, checkpoint: Checkpoint) -> None:
        self.checkpoint = checkpoint
        self._module: Any | None = None

    @property
    def dimension(self) -> int:
        return self.checkpoint.dimension

    def _verify(self) -> None:
        if not self.checkpoint.path.is_file():
            raise FileNotFoundError(f"{self.checkpoint.path} does not exist")
        actual = sha256_of(self.checkpoint.path)
        if actual != self.checkpoint.sha256:
            raise CheckpointMismatch(
                f"{self.checkpoint.path} has sha256 {actual}, expected {self.checkpoint.sha256}. "
                "A checkpoint that does not match the digest it was configured with is not the model this process "
                "was tested against."
            )

    def _load(self) -> Any:
        if self._module is None:
            self._verify()
            try:
                import torch
            except ImportError as error:  # pragma: no cover - exercised only where torch is absent
                raise RuntimeError("torch is required for TorchScriptBackbone; install the 'torch' extra") from error
            self._module = torch.jit.load(str(self.checkpoint.path), map_location="cpu").eval()
        return self._module

    def embed(self, patches: FloatArray) -> FloatArray:
        module = self._load()
        import torch

        batch = preprocess(patches, size=self.checkpoint.input_size)
        with torch.no_grad():
            output = module(torch.from_numpy(batch).float())
        features = np.asarray(output.detach().cpu().numpy(), dtype=float)
        if features.shape[1] != self.checkpoint.dimension:
            raise CheckpointMismatch(
                f"the model produced {features.shape[1]}-dimensional embeddings but the checkpoint declares "
                f"{self.checkpoint.dimension}"
            )
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        return np.asarray(np.divide(features, norms, out=np.zeros_like(features), where=norms > 0), dtype=float)
