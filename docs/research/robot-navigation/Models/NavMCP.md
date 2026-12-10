---
type: system
category: nav-harness
org: Lei et al. (Qwen-RobotNav authors)
released: 2026-08-31
params: VLM agent + Qwen-RobotNav 8B
weights: unclear
tasks:
  - EQA
  - ObjectNav
paper: https://arxiv.org/abs/2608.30396
tags:
  - robot-navigation/model
---

# NavMCP

"Scaffolding Foundation Models into Physical-World Agents Pushes the Frontier of Long-Horizon Navigation." The formal write-up of the agentic system around [[Qwen-RobotNav]]. A [[Navigation harness]] that couples a VLM reasoning agent with a [[Navigation foundation model]] executor, without retraining either.

The VLM decides what evidence to look for, where to search and when to stop. The NFM turns each semantic sub-goal into closed-loop motion. Three channels connect them:

- Intent: evidence needs → navigation calls.
- Observation: rollouts → source-grounded trajectory evidence.
- Memory: findings, negative evidence and open goals, kept across calls.

Results:

- SOTA on HM-EQA (76.7), MT-HM3D (54.4) and EXPRESS-Bench (79.27); see [[Embodied Question Answering]].
- Same agent and executor, but with an episodic interface instead: 14.9 points lower on HM-EQA. So the harness design itself is worth a lot.
- Unitree Go2: 78.3% success. The margin over the strongest baseline grows from 10 to 45 points as tasks get longer.

The name is a nod to the Model Context Protocol: the Qwen blog describes the NFM interface as "MCP for navigation".
