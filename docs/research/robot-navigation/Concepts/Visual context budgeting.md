---
type: concept
aliases:
  - Token budget
  - Codec allocation
tags:
  - robot-navigation/concept
---

# Visual context budgeting

A navigation VLA sees a long multi-camera video, but its context is limited and latency grows with tokens. So: which past frames to keep, and at what resolution?

| Approach                                                                                                                      | Used in                  |
| ----------------------------------------------------------------------------------------------------------------------------- | ------------------------ |
| Merge or prune tokens of old frames                                                                                           | [[Uni-NaVid]], StreamVLN |
| Budget-aware temporal sampling (fixed budget, sample history)                                                                 | [[NavFoM]] (BATS)        |
| Expose budget, temporal decay, per-camera weights and frame sampling as call arguments; randomize them in training            | [[Qwen-RobotNav]]        |
| Codec allocation: tokens in proportion to how much a view changed since the last frame (I-frames / P-frames) × recency × view | [[NavGPT VLA]]           |
| Pointing in the current frame, prefix-cached episodes for training                                                            | [[Robostral Navigate]]   |

Why it matters beyond accuracy: tasks need different memory. Instruction following needs long history to recall landmarks; tracking needs only the last few frames; object search switches mid-episode. Making it a call argument lets a [[Navigation harness]] choose per sub-task.

Also directly relevant to running these models on edge hardware, since token count drives latency.
