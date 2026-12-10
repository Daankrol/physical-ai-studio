---
type: model
category: nav-foundation-model
org: UCSD / USC / NVIDIA
released: 2024-12
weights: open
tasks:
  - VLN
r2r_ce_sr: 54.0
rxr_ce_sr: 49.3
paper: https://arxiv.org/abs/2412.04453
tags:
  - robot-navigation/model
---

# NaVILA

VLA for legged robots. The VLM outputs mid-level actions in language ("move forward 75 cm"), and a separate RL locomotion policy turns those into joint commands. An early, clean example of splitting reasoning from control ([[Dual-system architecture]]).

[[R2R-CE]] 54.0 / 49.0, [[RxR-CE]] 49.3 / 44.0 (SR / SPL). Now a baseline.
