---
type: system
category: modular-zero-shot
org: NYU / Meta
released: 2024-01
weights: open
tasks:
  - Mobile manipulation
paper: https://arxiv.org/abs/2401.12202
project: https://ok-robot.github.io/
tags:
  - robot-navigation/model
---

# OK-Robot

"What Really Matters in Integrating Open-Knowledge Models for Robotics", RSS 2024. The reference modular system for "pick X and drop it at Y" in real homes, zero-shot, on a Hello Robot Stretch.

Pipeline: scan the home once with an iPhone → voxel map with CLIP features ([[Spatial memory for navigation]]) → language query finds the object → navigate → LangSAM + AnyGrasp pick → find the drop location the same way → drop.

58.5% full pick-and-drop success over 171 trials in 10 unseen, cluttered homes; 82.4% after decluttering and better queries. The paper's main lesson is that the details of how the modules are combined matter as much as the models themselves.

Still a good baseline for what you get with no robot training data at all. Follow-up from the same group: DynaMem (dynamic spatio-semantic memory for changing scenes).
