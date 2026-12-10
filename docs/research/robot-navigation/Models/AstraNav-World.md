---
type: model
category: nav-world-model
org: AMAP (Alibaba) / PKU
released: 2025-12
params: 3B + 5B
backbone: Qwen2.5-VL + Wan2.2 video diffusion
weights: open
tasks:
  - VLN
r2r_ce_sr: 67.9
rxr_ce_sr: 72.9
paper: https://arxiv.org/abs/2512.21714
project: https://github.com/amap-cvlab/AstraNav-World
tags:
  - robot-navigation/model
---

# AstraNav-World

A navigation world model. Couples a diffusion video generator (Wan2.2) with a vision-language policy (Qwen2.5-VL) so that predicted future frames and planned actions are rolled out together and constrain each other. Zero-shot sim-to-real claimed. Inference checkpoint released Jan 2026.

[[R2R-CE]] 67.9 / 65.4, [[RxR-CE]] 72.9 / 61.5 (SR / SPL).

Represents the world-model direction; compare NVIDIA's [[GR00T N1.7 and N2|GR00T N2]] (world action model) on the manipulation side.
