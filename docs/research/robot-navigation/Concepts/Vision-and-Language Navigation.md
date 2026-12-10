---
type: concept
aliases:
  - VLN
  - VLN-CE
tags:
  - robot-navigation/concept
---

# Vision-and-Language Navigation

Follow a natural-language route instruction ("leave the bedroom, go down the hall, stop at the second door on the left") through an unseen building using camera input.

- Discrete VLN (R2R, 2018): the agent jumps between nodes of a pre-built navigation graph. Mostly historical now.
- VLN-CE (continuous environments, 2020): the agent moves with low-level actions or waypoints in Habitat. All current numbers are on [[R2R-CE]] and [[RxR-CE]].

How methods moved over time:

1. Task-specific models trained per benchmark.
2. Zero-shot LLM navigators (NavGPT, 2023) that reason over text descriptions of what the robot sees. Interpretable, but weak and slow.
3. VLM-based VLAs that output waypoints directly ([[NaVILA]], [[Uni-NaVid]], [[NavFoM]], StreamVLN).
4. Unified [[Navigation foundation model]]s plus a [[Navigation harness]] on top ([[Qwen-RobotNav]], [[NavGPT-3]]). RxR-CE reached human level (90.4 SR) in Oct 2026.

Main open problem: the sim-to-real gap. In one real-world evaluation (Wang et al. 2026, TASE), a monolithic RGB-only method dropped from 61% in simulation to 22% on a real robot, while a hierarchical system kept 51%.
