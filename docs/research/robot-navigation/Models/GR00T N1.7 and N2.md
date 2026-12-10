---
type: model
category: vla
org: NVIDIA
released: 2026-03
params: 3B (N1.7)
weights: open
tasks:
  - Manipulation
  - Loco-manipulation
project: https://developer.nvidia.com/isaac/GR00t
tags:
  - robot-navigation/model
---

# GR00T N1.7 and N2

NVIDIA's humanoid foundation models, announced at GTC 2026 (March).

- GR00T N1.7: 3B open reasoning VLA, weights on Hugging Face since April 2026. Pretrained on 20,854 h of human egocentric video.
- GR00T N2: "world action model" built on NVIDIA's DreamZero architecture. It predicts future world states before acting. NVIDIA claims more than 2× the success of leading VLAs on new tasks in new environments, based on its own evaluations. Planned for end of 2026.
- Runs on Jetson Thor (the same board [[Qwen-RobotNav]] uses for on-device nav).

Not a navigation model. Listed because it is the other big world-model bet, next to [[AstraNav-World]] on the navigation side.
