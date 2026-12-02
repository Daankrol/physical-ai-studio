# Train SARM on the OpenArm vial-handling dataset

[`library/scripts/train_sarm.py`](../../../scripts/train_sarm.py) runs the [LeRobot SARM workflow](https://huggingface.co/docs/lerobot/v0.7.0/sarm) in one Hugging Face Job. It trains in `single_stage` mode on [`iMaxxgx/openarm-vial-handling-v3`](https://huggingface.co/datasets/iMaxxgx/openarm-vial-handling-v3), using the `observation.images.overhead` camera, robot state, and task text. This mode uses episode position as the training target and does not need subtask annotations.

To add subtask labels and compare all three modes without uploading anything, see [Compare all three SARM modes locally](sarm-stages.md).

## Launch the job

You need Hugging Face Jobs credits and an `HF_TOKEN` in your environment. The token must be able to create the private model repo and, if publishing progress, write to the dataset. Pass the token as a job secret, not a script argument.

From the Studio repo root, replace `ACCOUNT` with your Hub username or organization and choose a new model repo:

```bash
uvx --from huggingface-hub hf jobs uv run \
  --flavor a10g-large --timeout 8h --secrets HF_TOKEN --detach \
  library/scripts/train_sarm.py \
  --model-repo ACCOUNT/openarm-vial-handling-sarm --publish-progress
```

Or submit the same job from Python using the Hugging Face Hub SDK:

```python
import os

from huggingface_hub import HfApi

job = HfApi().run_uv_job(
    "library/scripts/train_sarm.py",
    script_args=["--model-repo", "ACCOUNT/openarm-vial-handling-sarm", "--publish-progress"],
    flavor="a10g-large",
    timeout="8h",
    secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
)
print(job.url)
```

Omit `--publish-progress` if you want to inspect the results without changing the dataset. The job still saves the checkpoint, plots, and Parquet file in the private model repo. The dataset download is about 4.6 GB and takes place inside the job.

## Check the scores

The model repo contains `sarm_progress.parquet` and plots for the first three episodes. With `--publish-progress`, the script adds the same Parquet file at the dataset root without changing the recordings. It refuses to overwrite an existing progress file or publish against a newer dataset commit. If the dataset changes during the run, the files are still available in the private model repo.

The Parquet file has one row per frame: `index`, `episode_index`, `frame_index`, and `progress_sparse` in `[0, 1]`. By default the script scores every 15th frame plus the last frame of each episode and interpolates the rest. Set `--stride 1` for a prediction on every frame. This is offline scoring: the model sees frames on both sides of the target frame.

Check that the plotted scores make sense on pauses and corrections before using the file for [RA-BC](https://huggingface.co/docs/lerobot/v0.7.0/sarm#step-5b-train-policy-with-ra-bc). Scores on the training dataset alone do not measure how well the model generalizes.
