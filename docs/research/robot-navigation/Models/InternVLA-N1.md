---
type: model
category: nav-foundation-model
org: Shanghai AI Lab (Intern Robotics)
released: 2025-12
weights: open
tasks:
  - VLN
paper: https://arxiv.org/abs/2512.08186
project: https://internrobotics.github.io/internvla-n1-dualvln.github.io/
tags:
  - robot-navigation/model
---

# InternVLA-N1 (DualVLN)

"Ground Slow, Move Fast." Described as the first open [[Dual-system architecture|dual-system]] VLN foundation model.

- System 2 (VLM) does pixel-goal planning at low rate.
- System 1 (NavDP, a diffusion local policy) executes quickly and avoids dynamic obstacles.
- Two-stage curriculum: pretrain both systems with explicit pixel goals, then freeze and connect them through learned latent plans.

Weights on Hugging Face (`InternRobotics/InternVLA-N1-DualVLN`), training code in the InternNav framework. Same team also released StreamVLN (streaming VLN with slow-fast context).

Most usable open starting point if we ever want to fine-tune a navigation model ourselves.
