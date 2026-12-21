"""Appearance descriptors behind one interface, so the model is a choice and not the architecture.

A deployment usually ends up with two embedders: the fast one that runs everywhere and the heavy one that runs where
there is a GPU. Both have to produce the same thing - a unit-length vector where cosine similarity means "same person" -
so everything downstream (the gallery, the association, the metrics) is written once against that contract.

The descriptor here is deliberately not a neural network. It is colour and layout, which is weak on real data and
adequate for the synthetic scene, and it exists so the rest of the repository has a working, dependency-free path. A
torch backbone implements the same protocol and is used by changing one line.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

__all__ = ["AppearanceDescriptor", "Embedder", "TorchEmbedder", "l2_normalise"]


def l2_normalise(features: FloatArray) -> FloatArray:
    """Scale each row to unit length; an all-zero row stays zero rather than becoming NaN."""
    norms = np.linalg.norm(features, axis=-1, keepdims=True)
    normalised: FloatArray = np.divide(features, norms, out=np.zeros_like(features), where=norms > 0)
    return normalised


@runtime_checkable
class Embedder(Protocol):
    """What everything downstream needs from a model: patches in, unit vectors out."""

    @property
    def dimension(self) -> int: ...

    def embed(self, patches: FloatArray) -> FloatArray:
        """Map an array of patches shaped (n, h, w, 3) to (n, dimension) unit vectors."""
        ...


class AppearanceDescriptor:
    """Colour histograms over a spatial grid, concatenated and normalised.

    Splitting the patch into a grid is what makes it more than a colour average: a red jacket over blue trousers and the
    reverse produce the same overall colour but a different layout, and layout is most of what survives a camera change.

    The default is 4x4 because it was measured against 2x2 across three seeds and five scenes and won every one - see
    docs/EVALUATION.md. It costs 288 more values per embedding and five microseconds per gallery search.
    """

    def __init__(self, *, grid: tuple[int, int] = (4, 4), bins: int = 8) -> None:
        if grid[0] < 1 or grid[1] < 1 or bins < 2:
            raise ValueError("grid cells and bins must be positive, and bins at least two")
        self.grid = grid
        self.bins = bins

    @property
    def dimension(self) -> int:
        return self.grid[0] * self.grid[1] * 3 * self.bins

    def embed(self, patches: FloatArray) -> FloatArray:
        if patches.ndim != 4 or patches.shape[-1] != 3:
            raise ValueError("patches must be shaped (n, h, w, 3)")
        n, height, width, _ = patches.shape
        rows, columns = self.grid
        if height < rows or width < columns:
            raise ValueError("the patch is smaller than the grid")
        edges_y = np.linspace(0, height, rows + 1).astype(int)
        edges_x = np.linspace(0, width, columns + 1).astype(int)
        features = np.zeros((n, self.dimension), dtype=float)
        for r in range(rows):
            for c in range(columns):
                cell = patches[:, edges_y[r] : edges_y[r + 1], edges_x[c] : edges_x[c + 1], :]
                for channel in range(3):
                    values = np.clip(cell[..., channel], 0.0, 1.0)
                    indices = np.minimum((values * self.bins).astype(int), self.bins - 1)
                    offset = (r * columns + c) * 3 * self.bins + channel * self.bins
                    for i in range(n):
                        counts = np.bincount(indices[i].ravel(), minlength=self.bins)
                        features[i, offset : offset + self.bins] = counts / max(1, indices[i].size)
        return l2_normalise(features)


class TorchEmbedder:
    """A torch backbone behind the same protocol.

    Torch is imported inside the call rather than at module import: the CPU path has to work on a machine that has never
    installed it, and a repository that cannot run its own tests without a GPU is a repository whose tests stop running.
    """

    def __init__(self, model_name: str = "osnet_x0_25", *, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model: object | None = None

    @property
    def dimension(self) -> int:
        return 512

    def _load(self) -> object:
        if self._model is None:
            import torch  # noqa: F401  (imported for its side effect of failing loudly when absent)

            raise NotImplementedError(
                "wire a pretrained backbone here: torchreid's osnet_x0_25 or torchvision's resnet50 with the "
                "classification head removed. Until a checkpoint is provided this path refuses rather than "
                "returning an untrained network's output, which would be a number that looks like progress."
            )
        return self._model

    def embed(self, patches: FloatArray) -> FloatArray:
        model = self._load()
        raise NotImplementedError(f"{self.model_name} on {self.device}: {model!r}")
