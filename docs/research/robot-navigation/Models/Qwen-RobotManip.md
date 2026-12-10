---
type: model
category: vla
org: Alibaba Qwen
released: 2026-06
params: 4B
backbone: Qwen3.5-4B VL + flow-matching DiT action expert
weights: closed
tasks:
  - Manipulation
  - Mobile manipulation
paper: https://arxiv.org/abs/2606.17846
project: https://qwen.ai/blog?id=qwen-robotmanip
tags:
  - robot-navigation/model
---

# Qwen-RobotManip

The manipulation VLA in the Qwen-Robot Suite, sibling of [[Qwen-RobotNav]]. "Alignment before scale": all robots' states and actions are mapped into one 80-dim vector that covers single-arm, dual-arm, dexterous hand and mobile manipulation. About 38,100 h of pretraining data, only from open-source robot datasets and human videos.

Closed weights (same statement as Qwen-RobotNav). Together the two show Alibaba's view of the stack: separate nav and manip models under a planner LLM.
