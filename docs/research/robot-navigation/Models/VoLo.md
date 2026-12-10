---
type: system
category: mm-harness
org: Chen et al.
released: 2026-06-05
weights: unclear
tasks:
  - Manipulation
  - Orchestration
paper: https://arxiv.org/abs/2606.07723
project: https://chicychen.github.io/VoLo/
tags:
  - robot-navigation/model
---

# VoLo

"A Physical Orchestrator for Open-Vocabulary Long-Horizon Manipulation." The manipulation counterpart of [[NavGPT-3]].

VoLoAgent is a VLM that plans, monitors and recovers, and treats a VLA or world-action model as an _interruptible_ tool it can steer mid-rollout, next to vision models and action primitives. They call this setting Physical Orchestration: in the physical world the timing of tool calls matters because the world does not pause while the model reasons.

Introduces the RoboVoLo benchmark (common sense, memory/state tracking, complex references, world knowledge) with failure-mode diagnostics. Beats single VLA, single VLM and plain tool-based systems; validated on real robots.

Relevant for the "put X on Y" half of the problem; see [[Open-vocabulary mobile manipulation]].
