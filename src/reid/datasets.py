"""Reading a real benchmark, so the harness can produce the number that matters.

Market-1501 is the reference point every re-identification result is quoted against. Its layout is a convention rather
than a format - filenames carry the ground truth, and the splits are directories - which means a loader is mostly a set
of rules about names, and the rules are exactly where a loader goes wrong quietly.

The conventions this implements, and refuses to guess at:

* ``bounding_box_train/0002_c1s1_000451_03.jpg`` - identity, camera, sequence and frame, in that order. Identity 0 and
  identity -1 are junk and distractors in the official protocol and are dropped, not silently kept.
* A camera id is the digit after ``c``. Identity 1501 is a distractor set and is kept out of the evaluation split.
* The query and gallery sets are directory names. A run that mixes them is not a Market-1501 result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

__all__ = ["Item", "load_market1501", "read_image"]

_PATTERN = re.compile(r"^(?P<identity>-?\d+)_c(?P<camera>\d+)s\d+_\d+_\d+\.jpg$")
_JUNK_IDENTITIES = {-1, 0}


@dataclass(frozen=True)
class Item:
    """One cropped person image and the ground truth the filename carries."""

    path: Path
    identity: int
    camera: int


def load_market1501(root: Path, split: str) -> list[Item]:
    """Read one split of a Market-1501 directory: ``bounding_box_train``, ``query`` or ``bounding_box_test``."""
    directory = root / split
    if not directory.is_dir():
        raise FileNotFoundError(
            f"{directory} is not a directory; splits are bounding_box_train, query, bounding_box_test"
        )
    items: list[Item] = []
    unreadable: list[str] = []
    for path in sorted(directory.iterdir()):
        match = _PATTERN.match(path.name)
        if match is None:
            unreadable.append(path.name)
            continue
        identity = int(match.group("identity"))
        if identity in _JUNK_IDENTITIES or identity == 1501:
            continue
        items.append(Item(path=path, identity=identity, camera=int(match.group("camera"))))
    if unreadable:
        raise ValueError(
            f"{len(unreadable)} files in {split} do not follow the identity_camera_sequence_frame convention, "
            f"starting with {unreadable[0]}"
        )
    if not items:
        raise ValueError(f"{split} contains no usable items")
    return items


def read_image(path: Path, size: tuple[int, int] = (128, 64)) -> NDArray[np.float64]:
    """Read one crop as a float array in [0, 1], resized to the shape the embedder expects."""
    from PIL import Image

    with Image.open(path) as image:
        resized = image.convert("RGB").resize((size[1], size[0]))
        pixels: NDArray[np.float64] = np.asarray(resized, dtype=float) / 255.0
        return pixels
