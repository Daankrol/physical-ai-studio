---
type: model
category: nav-foundation-model
org: AMAP (Alibaba) / PKU
released: 2025-09
params: 3B
weights: open
tasks:
  - VLN
  - PointNav
  - ObjectNav
  - Exploration
r2r_ce_sr: 69.5
rxr_ce_sr: 73.6
paper: https://arxiv.org/abs/2509.25687
project: https://github.com/amap-cvlab/OmniNav
tags:
  - robot-navigation/model
---

# OmniNav

ICLR 2026. Unified framework for instruction-goal, object-goal, point-goal navigation and frontier-based exploration, with a fast-slow ([[Dual-system architecture]]) setup.

[[R2R-CE]] 69.5 / 66.1, [[RxR-CE]] 73.6 / 62.0 (SR / SPL). Strongest open-weight model on these benchmarks that I found.

Checkpoints released: slow-fast system for OVON (Feb 2026), flow-matching checkpoints for R2R, RxR and OVON (Sep 2026). Built on Habitat (habitat-lab 0.1.7 / 0.2.3).
