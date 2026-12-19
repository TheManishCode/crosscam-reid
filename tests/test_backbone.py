"""Checkpoint verification and preprocessing are tested without torch, because both are where quiet errors live."""

from pathlib import Path

import numpy as np
import pytest

from reid.backbone import Checkpoint, CheckpointMismatch, TorchScriptBackbone, preprocess, sha256_of


def test_the_digest_of_a_file_is_stable(tmp_path: Path):
    path = tmp_path / "weights.pt"
    path.write_bytes(b"not really a checkpoint")
    assert sha256_of(path) == sha256_of(path)
    assert len(sha256_of(path)) == 64


def test_a_checkpoint_that_does_not_match_its_digest_is_refused(tmp_path: Path):
    path = tmp_path / "weights.pt"
    path.write_bytes(b"one thing")
    backbone = TorchScriptBackbone(Checkpoint(path=path, sha256="0" * 64, dimension=512))
    with pytest.raises(CheckpointMismatch) as error:
        backbone.embed(np.zeros((1, 8, 4, 3)))
    assert "sha256" in str(error.value)


def test_a_missing_checkpoint_says_which_path(tmp_path: Path):
    backbone = TorchScriptBackbone(Checkpoint(path=tmp_path / "absent.pt", sha256="0" * 64, dimension=512))
    with pytest.raises(FileNotFoundError, match="absent.pt"):
        backbone.embed(np.zeros((1, 8, 4, 3)))


def test_preprocessing_puts_channels_first_and_normalises():
    patches = np.full((2, 8, 4, 3), 0.5)
    batch = preprocess(patches, size=(4, 2))
    assert batch.shape == (2, 3, 4, 2)
    # 0.5 minus the ImageNet mean, divided by the standard deviation, for the red channel.
    assert batch[0, 0, 0, 0] == pytest.approx((0.5 - 0.485) / 0.229)


def test_preprocessing_keeps_the_patch_when_it_is_already_the_right_size():
    patches = np.zeros((1, 4, 2, 3))
    patches[0, 0, 0] = [1.0, 0.0, 0.0]
    batch = preprocess(patches, size=(4, 2))
    assert batch[0, 0, 0, 0] == pytest.approx((1.0 - 0.485) / 0.229)


def test_preprocessing_refuses_a_nan():
    patches = np.zeros((1, 4, 2, 3))
    patches[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        preprocess(patches)
