# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001

"""Stage the OpenArm vial-handling dataset and episode split for local SARM training."""

import json
import random
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

repo = "iMaxxgx/openarm-vial-handling-v3"
root = Path("datasets") / repo
snapshot = Path(
    snapshot_download(
        repo,
        repo_type="dataset",
        revision="dd318c8e3e69f717e080ffb4ad4ca9a1f554b6db",
        allow_patterns=[
            "meta/*.json",
            "meta/tasks.parquet",
            "meta/episodes/*/*.parquet",
            "data/*/*.parquet",
            "videos/*/*/*.mp4",
        ],
    ),
)
# Only metadata needs to be writable. Don't annotate the shared Hub cache.
root.mkdir(parents=True, exist_ok=False)
shutil.copytree(snapshot / "meta", root / "meta")
for folder in ("data", "videos"):
    (root / folder).symlink_to(snapshot / folder, target_is_directory=True)

info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
ids = list(range(info["total_episodes"]))
random.Random(42).shuffle(ids)  # noqa: S311 - Reproducible ML split, not cryptography.
n_holdout = round(0.2 * len(ids))
Path("holdout.json").write_text(json.dumps(ids[:n_holdout]), encoding="utf-8")
Path("train.json").write_text(json.dumps(ids[n_holdout:]), encoding="utf-8")

# LeRobot loads its CLIP backbone from this working-directory path when present.
snapshot_download(
    "openai/clip-vit-base-patch32",
    revision="c237dc49a33fc61debc9276459120b7eac67e7ef",
    local_dir="openai/clip-vit-base-patch32",
    allow_patterns=["*.json", "merges.txt", "model.safetensors"],
)
