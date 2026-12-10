---
type: model
category: nav-foundation-model
org: AMAP CV Lab (Alibaba)
released: 2026-02
params: 4B
weights: unclear
tasks:
  - VLN
  - PointNav
  - ObjectNav
  - POI-Goal
  - Tracking
r2r_ce_sr: 66.4
rxr_ce_sr: 69.3
paper: https://arxiv.org/abs/2602.11598
project: https://github.com/amap-cvlab/ABot-Navigation
tags:
  - robot-navigation/model
---

# ABot-N0

Unified VLA [[Navigation foundation model]] over five tasks (point-goal, object-goal, instruction following, POI-goal, person following). Claims SOTA on seven leaderboards at release. Superseded by [[ABot-N1]].

[[R2R-CE]] 66.4 / 63.9, [[RxR-CE]] 69.3 / 60.0 (SR / SPL), [[EVT-Bench]] tracking rate 87.6.

A Hugging Face issue asking for model weights was still open in Feb 2026.
