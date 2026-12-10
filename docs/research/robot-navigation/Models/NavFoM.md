---
type: model
category: nav-foundation-model
org: PKU / Galbot
released: 2025-09-15
params: 7B
weights: unclear
tasks:
  - VLN
  - ObjectNav
  - Tracking
  - Driving
r2r_ce_sr: 61.7
rxr_ce_sr: 64.4
paper: https://arxiv.org/abs/2509.12129
project: https://pku-epic.github.io/NavFoM-Web/
tags:
  - robot-navigation/model
---

# NavFoM

"Embodied Navigation Foundation Model", ICLR 2026. The first model that was trained cross-embodiment and cross-task at the same time: 8M samples from quadrupeds, drones, wheeled robots and cars, covering VLN, object search, tracking and driving.

- Temporal-Viewpoint Indicator (TVI) tokens tell the model which camera and timestep each image comes from, so any camera setup works.
- Budget-Aware Temporal Sampling (BATS) keeps history within a fixed token budget. Precursor of the knobs in [[Qwen-RobotNav]] (see [[Visual context budgeting]]).
- Planning head predicts trajectories; a normal LM head handles QA.
- Real robot setup: model on a remote RTX 5090 server, robots send compressed observations over the internet, the local planner on each robot turns the trajectory into velocity/joint commands.

[[R2R-CE]] 61.7 / 55.3, [[RxR-CE]] 64.4 / 56.2 (SR / SPL). Now outperformed, but it set the template that [[Qwen-RobotNav]] and [[NavGPT VLA]] follow. Predecessor: [[Uni-NaVid]].
