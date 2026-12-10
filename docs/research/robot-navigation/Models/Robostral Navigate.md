---
type: model
category: nav-foundation-model
org: Mistral AI
released: 2026-07-08
params: 8B
backbone: Mistral in-house grounding VLM
weights: closed
tasks:
  - VLN
r2r_ce_sr: 77.4
rxr_ce_sr: 75.1
paper: https://arxiv.org/abs/2607.20785
project: https://mistral.ai/news/robostral-navigate/
tags:
  - robot-navigation/model
---

# Robostral Navigate

Mistral's first robotics model. An 8B [[Navigation foundation model]] for [[Vision-and-Language Navigation|instruction following]] from a single RGB camera: no depth, no LiDAR, no map. Commercial; Mistral asks customers to contact them.

- Navigation via pointing: predicts the image coordinates of where to go in the current view plus the arrival heading. Falls back to metric displacement ("2 m forward, 1.5 m left, turn 25°") when the target is out of view. Pointing makes it robust to camera intrinsics and world scale.
- Initialized from Mistral's own grounding VLM (pointing, counting, localization), not an open-source VLM.
- Trained only in simulation: about 2.4M trajectories over 350k scenes.
- Prefix-caching training: a tree attention mask packs a whole episode into one sequence, 22× fewer training tokens.
- Online RL (CISPO) after SFT: +3.2% SR, not plateaued yet.
- Runs on wheeled, legged and flying robots.

Results: [[R2R-CE]] 76.6 SR val-unseen in the blog post (77.4 SR / 74.2 SPL in the table of [[NavGPT-3]]), 79.4 val-seen. [[RxR-CE]] 75.1 SR. Best single-camera method on R2R-CE until [[NavGPT VLA]].

Worth noting: it is the only top model here that is single-camera and pure-sim, which makes it the cheapest hardware story.
