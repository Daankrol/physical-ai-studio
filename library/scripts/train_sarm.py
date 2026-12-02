# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "huggingface-hub==1.33.0",
#     "lerobot[dataset,sarm,training]==0.7.0",
#     "torch==2.11.0+cu128",
#     "torchvision==0.26.0+cu128",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu128" }
# torchvision = { index = "pytorch-cu128" }
# ///

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Train SARM on the OpenArm vial-handling dataset and score its frames in a Hugging Face Job."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess  # noqa: S404 - Run the pinned LeRobot CLI without a shell.
import sys
import tempfile
from contextlib import chdir
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from huggingface_hub import HfApi

DATASET = "iMaxxgx/openarm-vial-handling-v3"
IMAGE_KEY = "observation.images.overhead"
STATE_KEY = "observation.state"
PROGRESS_FILE = "sarm_progress.parquet"
CLIP_REPO = "openai/clip-vit-base-patch32"
# Hugging Face's safetensors conversion of the exact backbone used by LeRobot SARM.
CLIP_REVISION = "c237dc49a33fc61debc9276459120b7eac67e7ef"
logger = logging.getLogger(__name__)


def _dataset_revision(api: HfApi, *, publish_progress: bool) -> str:
    if publish_progress:
        api.auth_check(DATASET, repo_type="dataset", write=True)
    revision = api.dataset_info(DATASET).sha
    if revision is None or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        msg = "Could not get the dataset's commit SHA."
        raise ValueError(msg)
    if publish_progress and api.file_exists(DATASET, PROGRESS_FILE, repo_type="dataset", revision=revision):
        msg = f"The dataset already has {PROGRESS_FILE}; refusing to overwrite it."
        raise ValueError(msg)
    return revision


def _train(root: Path, revision: str, output: Path, steps: int, batch_size: int) -> Path:
    # The pinned LeRobot CLI owns the SARM training loop and checkpoint format.
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_train",
            f"--dataset.repo_id={DATASET}",
            f"--dataset.root={root}",
            f"--dataset.revision={revision}",
            "--dataset.video_backend=pyav",
            "--reward_model.type=sarm",
            "--reward_model.annotation_mode=single_stage",
            "--reward_model.device=cuda",
            f"--reward_model.image_key={IMAGE_KEY}",
            f"--reward_model.state_key={STATE_KEY}",
            "--reward_model.max_rewind_steps=0",
            "--reward_model.push_to_hub=false",
            "--trackio.enable=false",
            "--num_workers=0",
            f"--steps={steps}",
            f"--save_freq={steps}",
            f"--batch_size={batch_size}",
            f"--output_dir={output}",
        ],
        check=True,
    )
    return output / "checkpoints" / "last" / "pretrained_model"


def _episode_progress(start: int, stop: int, stride: int, predict: Callable[[list[int]], list[float]]) -> list[float]:
    import numpy as np  # noqa: PLC0415

    anchors = list(range(start, stop, stride))
    if not anchors:
        msg = "Cannot score an empty episode."
        raise ValueError(msg)
    if anchors[-1] != stop - 1:
        anchors.append(stop - 1)
    values = np.asarray(predict(anchors))
    if values.shape != (len(anchors),) or not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
        msg = f"Invalid SARM scores for episode starting at frame {start}."
        raise ValueError(msg)
    return np.interp(range(start, stop), anchors, values).tolist()


def _score(root: Path, revision: str, checkpoint: Path, args: argparse.Namespace) -> Path:  # noqa: PLR0914
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata  # noqa: PLC0415
    from lerobot.rewards.sarm.compute_rabc_weights import visualize_sarm_predictions  # noqa: PLC0415
    from lerobot.rewards.sarm.modeling_sarm import SARMRewardModel  # noqa: PLC0415
    from lerobot.rewards.sarm.processor_sarm import make_sarm_pre_post_processors  # noqa: PLC0415
    from torch.utils.data import DataLoader, Subset  # noqa: PLC0415

    model = SARMRewardModel.from_pretrained(checkpoint, local_files_only=True, strict=True).to("cuda").eval()
    meta = LeRobotDatasetMetadata(DATASET, root=root, revision=revision)
    offsets = [i / meta.fps for i in model.config.observation_delta_indices]
    dataset = LeRobotDataset(
        DATASET,
        root=root,
        revision=revision,
        delta_timestamps={IMAGE_KEY: offsets, STATE_KEY: offsets},
        video_backend="pyav",
    )
    preprocess, _ = make_sarm_pre_post_processors(model.config, dataset_stats=meta.stats, dataset_meta=meta)
    for step in preprocess.steps:
        if hasattr(step, "eval"):
            step.eval()

    def predict(indices: list[int]) -> list[float]:
        predictions: list[float] = []
        for batch in DataLoader(Subset(dataset, indices), batch_size=args.batch_size):
            features = preprocess(batch)
            progress = model.calculate_rewards(
                text_embeddings=features["text_features"],
                video_embeddings=features["video_features"],
                state_features=features["state_features"],
                lengths=features["lengths"],
                frame_index=model.config.n_obs_steps // 2,
            )
            predictions.extend(progress.tolist())
        return predictions

    episode_indices, frame_indices, progress = [], [], []
    for episode_index in range(dataset.num_episodes):
        episode = meta.episodes[episode_index]
        start, stop = episode["dataset_from_index"], episode["dataset_to_index"]
        if start != len(progress):
            msg = f"Unexpected frame offset for episode {episode_index}: {start}."
            raise ValueError(msg)
        progress.extend(_episode_progress(start, stop, args.stride, predict))
        episode_indices.extend([episode_index] * (stop - start))
        frame_indices.extend(range(stop - start))
        logger.info("Scored episode %d/%d", episode_index + 1, dataset.num_episodes)

    if len(progress) != dataset.num_frames:
        msg = f"Expected {dataset.num_frames} progress rows, got {len(progress)}."
        raise ValueError(msg)
    table = pa.table({
        "index": pa.array(range(len(progress)), type=pa.int64()),
        "episode_index": pa.array(episode_indices, type=pa.int64()),
        "frame_index": pa.array(frame_indices, type=pa.int64()),
        "progress_sparse": pa.array(progress, type=pa.float32()),
    })
    metadata = {"dataset_revision": revision, "stride": str(args.stride)}
    if args.model_repo:
        metadata["reward_model_path"] = args.model_repo
    progress_path = checkpoint / PROGRESS_FILE
    pq.write_table(table.replace_schema_metadata(metadata), progress_path)

    if args.num_visualizations:
        visualize_sarm_predictions(
            dataset=dataset,
            reward_model=model,
            preprocess=preprocess,
            episode_indices=list(range(min(args.num_visualizations, dataset.num_episodes))),
            head_mode="sparse",
            output_dir=checkpoint / "sarm_viz",
            stride=args.stride,
        )
    return progress_path


def _download_dataset(revision: str) -> Path:
    from huggingface_hub import hf_hub_download, snapshot_download  # noqa: PLC0415

    info_path = hf_hub_download(DATASET, "meta/info.json", repo_type="dataset", revision=revision)
    info = json.loads(Path(info_path).read_text(encoding="utf-8"))
    expected = {
        "codebase_version": "v3.0",
        "total_tasks": 1,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    cameras = {"observation.images.useful_left", IMAGE_KEY, "observation.images.useful_right"}
    features = {"action", "timestamp", "frame_index", "episode_index", "index", "task_index", STATE_KEY} | cameras
    if any(info.get(key) != value for key, value in expected.items()) or set(info["features"]) != features:
        msg = "Expected the OpenArm vial-handling dataset's single-task LeRobot v3 schema."
        raise ValueError(msg)
    return Path(
        snapshot_download(
            DATASET,
            repo_type="dataset",
            revision=revision,
            allow_patterns=["meta/*.json", "meta/tasks.parquet", "meta/episodes/*/*.parquet", "data/*/*.parquet"]
            + [f"videos/{camera}/*/*.mp4" for camera in sorted(cameras)],
        ),
    )


def _run(args: argparse.Namespace) -> None:
    import torch  # noqa: PLC0415
    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415
    from huggingface_hub.utils import validate_repo_id  # noqa: PLC0415

    if not torch.cuda.is_available():
        msg = "SARM requires a CUDA GPU for this script. Use a GPU Hugging Face Job."
        raise RuntimeError(msg)
    api = HfApi()
    revision = _dataset_revision(api, publish_progress=args.publish_progress)
    if args.model_repo:
        validate_repo_id(args.model_repo)
        api.whoami()
        if api.repo_exists(args.model_repo):
            msg = f"Model repo {args.model_repo} already exists; choose a new repo."
            raise ValueError(msg)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = _download_dataset(revision)
    with tempfile.TemporaryDirectory() as work_dir, chdir(work_dir):
        # LeRobot uses this relative repo ID as a local path when it exists in the working directory.
        snapshot_download(
            CLIP_REPO,
            local_dir=Path(work_dir) / CLIP_REPO,
            revision=CLIP_REVISION,
            allow_patterns=["*.json", "merges.txt", "model.safetensors"],
        )
        checkpoint = _train(root, revision, output / "train", args.steps, args.batch_size)
        progress_path = _score(root, revision, checkpoint, args)
    logger.info("Wrote %s", progress_path)

    if args.model_repo:
        api.create_repo(args.model_repo, private=True)
        commit = api.upload_folder(
            repo_id=args.model_repo,
            folder_path=checkpoint,
            allow_patterns=["config.json", "model.safetensors", PROGRESS_FILE, "sarm_viz/*.png"],
            commit_message=f"Upload SARM trained on {DATASET}@{revision}",
        )
        logger.info("Model and scores: %s", commit.commit_url)
    if args.publish_progress:
        commit = api.upload_file(
            repo_id=DATASET,
            repo_type="dataset",
            path_or_fileobj=progress_path,
            path_in_repo=PROGRESS_FILE,
            parent_commit=revision,
            commit_message="Add SARM progress scores",
        )
        logger.info("Dataset progress: %s", commit.commit_url)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000, help="LeRobot training steps (default: 5000).")
    parser.add_argument("--batch-size", type=int, default=8, help="Training and scoring batch size (default: 8).")
    parser.add_argument("--stride", type=int, default=15, help="Score every N frames and interpolate (default: 15).")
    parser.add_argument("--num-visualizations", type=int, default=3, help="Episode plots to save (default: 3).")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sarm"), help="New directory for the run.")
    parser.add_argument("--model-repo", help="New private Hub model repo for the checkpoint, scores, and plots.")
    parser.add_argument("--publish-progress", action="store_true", help=f"Add {PROGRESS_FILE} to {DATASET}.")
    args = parser.parse_args(argv)
    if min(args.steps, args.batch_size, args.stride) < 1 or args.num_visualizations < 0:
        parser.error("Steps, batch size and stride must be positive; visualizations must be non-negative.")
    if (args.publish_progress or os.environ.get("JOB_ID")) and not args.model_repo:
        parser.error("Hugging Face Jobs and --publish-progress require --model-repo to save the artifacts.")
    if args.model_repo and "/" not in args.model_repo:
        parser.error("Use a namespaced --model-repo (ACCOUNT/REPO).")
    return args


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    _run(_parse_args())
