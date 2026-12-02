# Compare all three SARM modes locally

Use one set of annotations to compare `single_stage`, `dense_only`, and `dual` on the OpenArm vial-handling dataset (`iMaxxgx/openarm-vial-handling-v3`). The [Studio script](../../../scripts/train_sarm.py) only runs `single_stage`, so this guide uses LeRobot 0.7 directly. Nothing in the workflow below uploads to the Hub.

## 1. Agree on visible stage boundaries

The bimanual task picks up the right vial from the blue rack, picks up the left vial from the black rack, swirls the left vial and pours it into the right vial, then places both vials in the deposit racks. Left and right refer to the robot's arms, not the sides of the video.

| Coarse stage                   | Dense stage                       | End the dense stage when...                                            |
| ------------------------------ | --------------------------------- | ---------------------------------------------------------------------- |
| Pick up both vials             | Pick up right vial from blue rack | The right vial is lifted clear of the blue rack in the right gripper.  |
| Pick up both vials             | Pick up left vial from black rack | The left vial is lifted clear of the black rack in the left gripper.   |
| Swirl and pour into right vial | Swirl left vial                   | The left arm finishes swirling and moves the left vial over the right. |
| Swirl and pour into right vial | Pour left vial into right vial    | Pouring finishes and the left vial tilts back upright.                 |
| Deposit both vials             | Place vials in deposit racks      | Both vials rest in the deposit racks after both grippers release them. |

Use the same labels and order in every successful episode. Keep a pause in the current stage rather than inventing a transition. The LeRobot annotator samples video at 1 FPS and reports whole seconds, so combine adjacent steps if you can't reliably see their boundary. Don't force a failed episode to include a stage it never reached; keep failed clips for evaluation if you have them.

## 2. Prepare a local dataset and split

Run the commands below from the Studio repo root in Bash. Use a fresh directory, a free CUDA GPU, and `ffmpeg` on `PATH`. The recordings take about 4.6 GB. The default local annotation model alone takes about 62 GB on disk; use a high-memory GPU such as an 80 GB A100 for that step.

```bash
mkdir -p outputs/sarm-stages
cd outputs/sarm-stages
uv venv --python 3.12 .venv
PY="$PWD/.venv/bin/python"
uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu128 \
  'torch==2.11.0+cu128' 'torchvision==0.26.0+cu128'
uv pip install --python "$PY" 'lerobot[dataset,sarm,training]==0.7.0' 'huggingface-hub==1.33.0'

"$PY" ../../library/scripts/prepare_dataset.py

export REPO=iMaxxgx/openarm-vial-handling-v3
ROOT="$PWD/datasets/$REPO"
CAMERA=observation.images.overhead
# The upstream annotation and scoring tools look for the local dataset here.
export HF_LEROBOT_HOME="$PWD/datasets"
```

If you know which episodes came from the same recording session, group them before splitting instead of using the random episode split above. Once you've set the split, reuse it for all three runs.

## 3. Annotate a pilot, then the training split

Download the pinned Qwen weights and configs as local files. The annotation tool writes boundary columns to `meta/episodes/` and temporal proportions to `meta/temporal_proportions_{sparse,dense}.json` in the local copy. Generate both sets together: `dense_only` uses the same dense labels as `dual` and substitutes its own whole-task sparse stage.

```bash
"$PY" -m huggingface_hub.cli.hf download Qwen/Qwen3-VL-30B-A3B-Instruct \
  --revision 9c4b90e1e4ba969fd3b5378b57d966d725f1b86c \
  --include '*.safetensors' --include '*.json' --include 'merges.txt' \
  --local-dir "$PWD/qwen"

export COARSE='Pick up both vials,Swirl and pour into right vial,Deposit both vials'
export DENSE='Pick up right vial from blue rack,Pick up left vial from black rack,Swirl left vial,Pour left vial into right vial,Place vials in deposit racks'
mapfile -t TRAIN < <("$PY" -c 'import json; print(*json.load(open("train.json")), sep="\n")')

annotate_sarm() {
  "$PY" -m lerobot.data_processing.sarm_annotations.subtask_annotation \
    --repo-id "$REPO" --video-key "$CAMERA" --model "$PWD/qwen" \
    --sparse-subtasks "$COARSE" --dense-subtasks "$DENSE" "$@"
}

annotate_sarm --episodes "${TRAIN[@]:0:12}" --num-visualizations 0
"$PY" -m lerobot.data_processing.sarm_annotations.subtask_annotation \
  --repo-id "$REPO" --video-key "$CAMERA" --visualize-only --visualize-type both \
  --episodes "${TRAIN[@]:0:12}" --output-dir annotation-pilot
```

Inspect `annotation-pilot/`. Check the swirl-to-pour transition and the final release of both vials into the deposit racks. If the overhead camera hides a grip or release, check `observation.images.useful_left` and `observation.images.useful_right` before accepting that boundary. Refine the labels and rerun the pilot if needed. When you're satisfied, annotate the entire training split, **including** the pilot:

```bash
annotate_sarm --episodes "${TRAIN[@]}" --num-visualizations 0
```

Don't use `--skip-existing` for this pass. It checks sparse annotations, so it can skip an episode whose dense annotations failed. The CLI can finish even if some annotations failed. Run the check below before training. If it reports a bad episode, correct its boundary columns in the local episode Parquet (frame numbers are relative to the episode), or remove the ID from `train.json` for **all three** runs. Rerun the check after any change. It computes the temporal proportions from the final training labels only.

```bash
"$PY" - "$ROOT" <<'PY'
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

root = Path(sys.argv[1])
train_ids = set(json.loads(Path("train.json").read_text()))
rows = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
for head, label_var in (("sparse", "COARSE"), ("dense", "DENSE")):
    labels = os.environ[label_var].split(",")
    proportions, usable = [], set()
    for row in rows:
        idx = row["episode_index"]
        if idx not in train_ids:
            continue
        start = row.get(f"{head}_subtask_start_frames")
        end = row.get(f"{head}_subtask_end_frames")
        length = row["dataset_to_index"] - row["dataset_from_index"]
        if (row.get(f"{head}_subtask_names") != labels or start is None or end is None
                or len(start) != len(labels) or len(end) != len(labels)
                or any(not 0 <= a < b <= length for a, b in zip(start, end))
                or any(b > a for b, a in zip(end[:-1], start[1:]))):
            continue
        durations = np.subtract(end, start)
        proportions.append(durations / durations.sum())
        usable.add(idx)
    if not usable or usable != train_ids:
        raise SystemExit(f"{head}: fix missing or invalid annotations for {sorted(train_ids - usable)}")
    weights = dict(zip(labels, np.mean(proportions, axis=0).tolist()))
    (root / "meta" / f"temporal_proportions_{head}.json").write_text(json.dumps(weights, indent=2))
    print(f"{head}: checked {len(usable)} training episodes")
PY
```

## 4. Train three models

For a smoke test, set `STEPS=10`. For the comparison, use the same full training budget for each mode and a new output directory if you already ran a smoke test. LeRobot may warn about missing annotations for the held-out episodes because it reads the full metadata table. Those episodes aren't in `train.json` and won't be sampled for training.

```bash
STEPS=5000
export OUT=train
for mode in single_stage dense_only dual; do
  "$PY" -m lerobot.scripts.lerobot_train \
    --dataset.repo_id="$REPO" --dataset.root="$ROOT" \
    --dataset.episodes="$(<train.json)" --dataset.video_backend=pyav \
    --reward_model.type=sarm --reward_model.annotation_mode="$mode" \
    --reward_model.image_key="$CAMERA" --reward_model.state_key=observation.state \
    --reward_model.max_rewind_steps=0 --reward_model.push_to_hub=false \
    --seed=42 --steps="$STEPS" --batch_size=8 --num_workers=0 \
    --trackio.enable=false --output_dir="$OUT/$mode"
done
```

## 5. Compare progress on held-out clips

Plot the same held-out episodes from each checkpoint. The Python scorer below takes explicit episode IDs; it does not upload anything. Pick clips with noticeable pauses or corrections for the first review.

```bash
"$PY" - <<'PY'
import json
import os
from pathlib import Path

from lerobot.rewards.sarm.compute_rabc_weights import load_sarm_resources, visualize_sarm_predictions

heldout = json.loads(Path("holdout.json").read_text())[:5]  # Replace with the clips you want to inspect.
for mode in ("single_stage", "dense_only", "dual"):
    checkpoint = Path(os.environ["OUT"]) / mode / "checkpoints/last/pretrained_model"
    dataset, model, preprocess = load_sarm_resources(os.environ["REPO"], str(checkpoint))
    visualize_sarm_predictions(
        dataset, model, preprocess, episode_indices=heldout,
        head_mode="sparse" if mode == "single_stage" else "both",
        output_dir=Path("comparison") / mode, stride=5,
    )
PY
```

Compare the five outputs against elapsed time and manually marked events: both vials picked up, pour finished, and both vials deposited. A useful score should move at those events, stay roughly level during pauses, and fall when the robot actually undoes progress. If you need a number, label pairs of held-out frames as “earlier task state,” “same,” or “later,” then measure how often each output gets the ordering right. Use the same pairs for every output. The training losses answer different questions and aren't a fair ranking.

To write a LeRobot-compatible Parquet for a run after reviewing its plots, call `compute_sarm_progress` directly rather than invoking the scorer CLI. Run this from the same directory and change `mode` to select the checkpoint:

```bash
"$PY" - <<'PY'
import os
from pathlib import Path

from lerobot.rewards.sarm.compute_rabc_weights import compute_sarm_progress

mode = "dual"
checkpoint = Path(os.environ["OUT"]) / mode / "checkpoints/last/pretrained_model"
compute_sarm_progress(
    dataset_repo_id=os.environ["REPO"], reward_model_path=str(checkpoint),
    output_path=f"sarm_progress_{mode}.parquet", num_visualizations=0,
    head_mode="sparse" if mode == "single_stage" else "both", stride=15,
)
PY
```

This scores the full dataset, not just the held-out clips. Check that the selected progress columns have one finite value in `[0, 1]` per frame before using them to weight policy training.
