---
type: system
category: mm-harness
org: Qiu et al.
released: 2026-10-11
weights: unclear
tasks:
  - Mobile manipulation
paper: https://arxiv.org/abs/2610.15572
project: https://connerqiu.github.io/look-before-you-move/
tags:
  - robot-navigation/model
---

# AIDA-OWMM

"Look Before You Move: Agent-Interface-Aligned Supervision for Open-World Mobile Manipulation", CoRL 2026. Directly about "find X, approach it, move it to receptacle Y".

Idea: train the VLM agent on demonstrations collected _through the same skill interface it will use at deployment_. A scripted teacher picks and executes skills, and it is designed to keep the target visible, recover a lost target, and approach for pick or place. Shortest-path labels don't teach an agent where to look; these demonstrations do. A shared [[Navigation harness|harness]] formats observations, history and outputs for both training and inference.

71.76% full-task success on 170 held-out sim episodes. 38% end-to-end on a real mobile robot with no extra training.

Takeaway: if you build a harness, the agent model should be trained or tuned against that exact harness.
