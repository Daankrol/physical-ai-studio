---
type: model
category: modular-zero-shot
org: Boston Dynamics AI Institute
released: 2023-12
weights: open
tasks:
  - ObjectNav
hm3d_objnav_sr: 52.5
paper: https://arxiv.org/abs/2312.03275
tags:
  - robot-navigation/model
---

# VLFM

Vision-Language Frontier Maps, ICRA 2024. Zero-shot [[Object-goal navigation]] with no navigation training: build an occupancy map from depth, find frontiers, score them with a VLM (BLIP-2) for how likely they lead to the target, go to the best one. Deployed on Spot.

[[HM3D ObjectNav]] 52.5 SR / 30.4 SPL. The standard representative of the classic modular approach (maps + foundation-model scoring) that learned models have now passed in simulation. Needs depth and odometry.

See also [[Spatial memory for navigation]].
