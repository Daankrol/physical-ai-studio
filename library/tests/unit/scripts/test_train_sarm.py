# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101

"""Tests for the standalone SARM job script."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

_sarm = run_path(str(Path(__file__).resolve().parents[3] / "scripts" / "train_sarm.py"))


def test_episode_progress_interpolates_to_last_frame() -> None:
    """Score the terminal frame even when it isn't on the stride."""
    predict = Mock(return_value=[0.0, 0.6, 1.0])
    assert _sarm["_episode_progress"](10, 15, 3, predict) == pytest.approx([0.0, 0.2, 0.4, 0.6, 1.0])
    predict.assert_called_once_with([10, 13, 14])


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -0.5, 1.2])
def test_episode_progress_rejects_bad_scores(invalid: float) -> None:
    """An invalid prediction must not make it into the published Parquet."""
    with pytest.raises(ValueError, match="Invalid SARM scores"):
        _sarm["_episode_progress"](10, 11, 1, Mock(return_value=[invalid]))


def test_publish_preflight_refuses_existing_progress() -> None:
    """Check write access and never overwrite an existing progress file."""
    api = Mock()
    revision = "a" * 40
    api.dataset_info.return_value = SimpleNamespace(sha=revision)
    api.file_exists.return_value = True

    with pytest.raises(ValueError, match="refusing to overwrite"):
        _sarm["_dataset_revision"](api, publish_progress=True)

    api.auth_check.assert_called_once_with(_sarm["DATASET"], repo_type="dataset", write=True)
    api.file_exists.assert_called_once_with(
        _sarm["DATASET"],
        _sarm["PROGRESS_FILE"],
        repo_type="dataset",
        revision=revision,
    )
