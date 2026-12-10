---
type: model
category: nav-foundation-model
org: AMAP CV Lab (Alibaba)
released: 2026-07-11
params: 4B slow + 2B fast
backbone: Qwen3.5-4B-VL + Qwen3.5-2B
weights: unclear
tasks:
  - VLN
  - PointNav
  - ObjectNav
  - POI-Goal
  - Tracking
paper: https://arxiv.org/abs/2607.10383
project: https://amap-cvlab.github.io/ABot-Navigation/ABot-N1/
tags:
  - robot-navigation/model
---

# ABot-N1

Successor of [[ABot-N0]], from Alibaba's AMAP (maps) group. A [[Dual-system architecture]] [[Navigation foundation model]].

- Slow system: Qwen3.5-4B-VL reasons with explicit chain-of-thought over multi-view history and outputs pixel goals (a target pixel and an affordance pixel) as a universal anchor for all five tasks.
- Fast system: Qwen3.5-2B action expert takes the live observations plus the slow system's text and pixel goals, QFormer + MLP → continuous SE(2) waypoints at native control rate.
- The two run asynchronously; the fast side tracks the cached pixel goal while the slow side thinks.
- 30M pretraining samples, 8,423 3D scenes, 482 km of paths. Pretraining then GRPO.
- Adds POI-Goal: find a named shop/building and navigate to its physical entrance (outdoor to indoor). Uses 31M street-view pairs.

Reported: POI arrival 77.3% (+35.0 points), 95.4% / 92.9% SR in complex indoor / outdoor scenes. These are on their own new 3DGS benchmarks (ABotN-PointBench, ABotN-POIBench), so no third-party comparison yet.

Same pixel-goal idea as [[InternVLA-N1]] and pointing in [[Robostral Navigate]].
