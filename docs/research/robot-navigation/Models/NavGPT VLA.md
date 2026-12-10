---
type: model
category: nav-foundation-model
org: Adelaide University / Metacognition
released: 2026-10-07
params: 4B / 8B
backbone: Qwen3-VL-Instruct
weights: announced
tasks:
  - VLN
  - PointNav
  - ObjectNav
  - Tracking
  - Driving
  - EQA
r2r_ce_sr: 76.94
rxr_ce_sr: 82.39
paper: https://arxiv.org/abs/2610.10787
project: https://metacognitionai.github.io/NavGPT3/
tags:
  - robot-navigation/model
---

# NavGPT VLA

The low-level policy inside [[NavGPT-3]]. A [[Navigation foundation model]] that is also the strongest standalone policy on [[RxR-CE]] as of Nov 2026.

- Qwen3-VL-Instruct + MLP action head, predicts 8 waypoints (x, y, θ) in the agent frame and executes only the first before predicting again.
- Input: instruction plus up to 16 past observations, each with front/right/back/left views.
- Codec allocation for the visual token budget (see [[Visual context budgeting]]). The first frame of each view is a full "I-frame"; later "P-frames" get tokens in proportion to how much they changed (mean abs pixel diff of 64×64 thumbnails), times a recency and view weight. Budget randomized in [1024, 4096] tokens during training.
- Trained on about 19.28M effective records. The mix is organized by coverage, not benchmark size: capability (instruction following, ObjectNav exploration, tracking, driving), embodiment and camera rig (R2R/RxR rendered as both 4-view and front-only, RoboCasa robot nav demos, OpenScene/nuScenes driving), conditions/edge cases, and VL understanding (EQA, grounding).
- About 0.78 s per step for the 8B model.

|     | [[R2R-CE]] SR / SPL | [[RxR-CE]] SR / SPL |
| --- | ------------------- | ------------------- |
| 4B  | 74.33 / 68.13       | 81.41 / 69.86       |
| 8B  | 76.94 / 70.61       | 82.39 / 70.56       |

> [!note] Relevance to Physical AI Studio
> Uses RoboCasa navigation demos in training. RoboCasa is already a benchmark gym in Physical AI Studio. See [[Robot Navigation and Physical AI Studio]].
