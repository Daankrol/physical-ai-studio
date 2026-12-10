---
type: concept
aliases:
  - NFM
  - Navigation VLA
tags:
  - robot-navigation/concept
---

# Navigation foundation model

One VLM-based model, one set of weights, many navigation tasks: [[Vision-and-Language Navigation|instruction following]], point goal, [[Object-goal navigation|object goal]], target tracking, sometimes driving and [[Embodied Question Answering|EQA]]. Typically a pretrained VLM (Qwen-VL in most cases) plus a small action head that outputs a short trajectory of waypoints (x, y, heading). A local controller on the robot turns waypoints into velocity commands.

Common ingredients:

- Images tagged with camera and time (text tags or special tokens) so any camera rig works.
- A token budget for long history ([[Visual context budgeting]]).
- Millions of sim trajectories (Habitat on MP3D/HM3D scenes), plus driving data, generated video, and VQA data to keep the VLM's general skills.
- Often a [[Dual-system architecture]].

Lineage: [[Uni-NaVid]] → [[NavFoM]] → [[Qwen-RobotNav]] → [[NavGPT VLA]]. Others: [[ABot-N0]], [[ABot-N1]], [[OmniNav]], [[InternVLA-N1]], [[Robostral Navigate]], [[AstraNav-World]].

Why they are not enough alone: they are bounded episodes with no task-level memory, they drift on long instructions, and they cannot decide what evidence to look for. That's what the [[Navigation harness]] adds. See [[NavMCP]].

Tracked in [[Robot Navigation Models.base]].
