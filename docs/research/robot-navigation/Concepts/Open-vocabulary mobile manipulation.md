---
type: concept
aliases:
  - OVMM
  - Mobile manipulation
  - Move object X to location Y
tags:
  - robot-navigation/concept
---

# Open-vocabulary mobile manipulation

"Move the red mug from the kitchen to the desk in the office." Navigation plus manipulation from a free-form instruction, with objects not seen in training. This is the task from the meeting.

It breaks down into: find the object ([[Object-goal navigation]]), approach to a reachable base pose, pick, navigate to the destination, find the receptacle, place, check it worked. Each step can fail, so success multiplies down over the chain.

## Approaches

| Approach                                              | Examples                                                                | Notes                                                                                                            |
| ----------------------------------------------------- | ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Modular, zero-shot                                    | [[OK-Robot]], HomeRobot baselines, Affordance RAG                       | Semantic map + open-vocab detector + grasp planner + classic nav. No robot data. 58.5% in real homes (OK-Robot). |
| LLM orchestrator over skills / APIs                   | [[Gemini Robotics ER 2]] + Spot SDK, [[AIDA-OWMM]], [[VoLo]]            | Planner calls nav and pick/place skills as tools. AIDA: 71.8% sim, 38% real zero-shot.                           |
| Orchestrator over a learned nav model and a manip VLA | [[Qwen-RobotNav]] + [[Qwen-RobotManip]] (implied), [[NavGPT-3]] + a VLA | Best nav numbers, but nobody has published a full pick-and-place system in this style yet that I found.          |
| End-to-end VLA                                        | [[pi0.5 and pi0.7]], [[BEHAVIOR-1K]] winner, MoPA                       | Room-scale only. BEHAVIOR 2025 best: 26%.                                                                        |

Other 2026 work: MoPA (SOTA on ManiSkill-HAB, 76.3% on 4 real tasks), DREAM and BINDER (keep [[Spatial memory for navigation|scene memory]] updated while objects move), Semantic-3DGS grounding with reachability-aware base placement.

Benchmarks: [[HomeRobot OVMM]], [[BEHAVIOR-1K]], ManiSkill-HAB.
