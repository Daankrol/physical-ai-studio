---
type: model
category: nav-foundation-model
org: Alibaba Qwen
released: 2026-06-16
params: 2B / 4B / 8B
backbone: Qwen3-VL
weights: closed
tasks:
  - VLN
  - PointNav
  - ObjectNav
  - Tracking
  - Driving
  - EQA
r2r_ce_sr: 72.1
rxr_ce_sr: 76.5
hm3d_objnav_sr: 75.6
paper: https://arxiv.org/abs/2606.18112
project: https://qwen.ai/blog?id=qwen-robotnav
tags:
  - robot-navigation/model
---

# Qwen-RobotNav

Part of the Qwen-Robot Suite, next to [[Qwen-RobotManip]] and Qwen-RobotWorld (a video world model). It is a [[Navigation foundation model]] that the Qwen team designed to be called by an agent, not to run the whole task alone. The [[Navigation harness|agentic navigation]] framing is the main reason it came up in the meeting.

> [!warning] Closed weights
> The GitHub repo states there is no plan to release weights for Qwen-RobotNav or Qwen-RobotManip.

## How it works

- Qwen3-VL backbone plus a 4-layer MLP action head that outputs 8 waypoints (x, y, heading).
- Camera identity and time are passed as plain-text tags between image tokens (`Time step 0 Front View <image> ...`), so any camera rig works.
- Calls take three arguments: a sub-goal instruction, a task mode (VLN / PointNav / ObjNav / Tracking) and an observation config.
- The observation config is the interesting part, see [[Visual context budgeting]]. Four knobs are exposed at inference: visual token budget, temporal decay, per-camera weights, frame sample mode (random vs latest). All four are randomized during training so any setting works at test time.
- 15.6M training samples over five task families, plus 40K samples made by turning text-to-video generations into trajectories (video gen, VLM filter, monocular depth, kinematic filter).

## Agentic system

Two tiers. A planner LLM (Qwen3.7-Plus) splits long goals into sub-goals and calls Qwen-RobotNav for each segment, switching task mode and context strategy mid-episode. Memory has two levels: a short trajectory summary per segment and a persistent "evidence notebook" (searched regions, candidate object locations, rejected hypotheses). The follow-up paper [[NavMCP]] formalizes this.

## Results (self-reported)

| Benchmark                                      | Result                                    |
| ---------------------------------------------- | ----------------------------------------- |
| [[R2R-CE]] SR / SPL (8B)                       | 72.1 / 66.6                               |
| [[RxR-CE]] SR / SPL (8B)                       | 76.5 / 65.7                               |
| [[HM3D ObjectNav]] v2 SR (4B, RGB only)        | 75.6                                      |
| [[EVT-Bench]] tracking rate (4B)               | 90.0                                      |
| [[NAVSIM]] PDMS (4B)                           | 91.4                                      |
| [[Embodied Question Answering\|EXPRESS-Bench]] | +15.4% with 77% fewer steps vs prior best |

Scales from 2B to 8B; the 4B beats the 8B on ObjectNav and driving.

## Real robot

Unitree Go2 with only its built-in low-res camera. On-device inference on NVIDIA Jetson Thor at 196 ms (5.1 Hz). Zero-shot in unseen apartments and an exhibition hall (21.78 m route, then retrace it in reverse).

## Related

- Same group of authors as [[NavGPT-3]] and [[NavFoM]] (Jiazhao Zhang, Gengze Zhou).
- [[NavGPT VLA]] reimplements its token allocation and adds a scene-change score.
