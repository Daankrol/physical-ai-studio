---
type: concept
aliases:
  - ObjectNav
  - ObjNav
  - OVON
tags:
  - robot-navigation/concept
---

# Object-goal navigation

"Find a chair." The agent gets a category (closed set) or free text (open-vocabulary, e.g. HM3D-OVON) and must search an unknown building, then stop near and facing the object. This is the "find X" step of "move X to Y".

Two families:

- Modular zero-shot: build a map, pick frontiers using a VLM/LLM score. [[VLFM]], SG-Nav, WMNav, CogNav. Need depth and odometry.
- Learned end-to-end: [[Uni-NaVid]], [[Qwen-RobotNav]] (75.6 SR on HM3D v2 with RGB only), [[NavGPT-3]].

Different from instruction following: there is no route, so it needs exploration and common sense about where things usually are (towels in bathrooms). In the [[Qwen-RobotNav]] framing it also needs a different context strategy: broad history while exploring, tight recency while approaching ([[Visual context budgeting]]).

Benchmark: [[HM3D ObjectNav]].
