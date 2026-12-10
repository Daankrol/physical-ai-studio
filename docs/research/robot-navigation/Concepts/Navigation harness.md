---
type: concept
aliases:
  - Agentic navigation
  - Harness
  - Physical orchestration
tags:
  - robot-navigation/concept
---

# Navigation harness

The software around an LLM/VLM that lets it drive a robot: what context it sees, which tools it can call, what state is kept between calls, and what feedback comes back. Same idea as a coding-agent harness, applied to a body. [[NavGPT-3]] adds a _runtime_ above it that runs reasoning, acting and monitoring as threads and decides which one may move the robot.

Typical tools:

- Observe: current view, panorama, top-down map.
- Move: relative motion, go to a remembered node, or delegate to a [[Navigation foundation model]] / VLA with a sub-instruction.
- Memory: annotate places, record negative evidence ("no umbrella in room 3").
- Finish: explicit stop/answer.

Examples: [[NavGPT-3]], [[NavMCP]], the agentic mode of [[Qwen-RobotNav]], [[Gemini Robotics ER 2]] with robot APIs as tools, [[VoLo]] and [[AIDA-OWMM]] for manipulation.

## What the evidence says (Nov 2026)

- Harness design changes results a lot. Map + backtrack tools took GPT-6 Astra from 72 to 83 SR on an R2R-CE subset ([[NavGPT-3]] Table 3). [[NavMCP]] gains 14.9 points on HM-EQA over an episodic interface with the same models.
- A strong LLM in a good harness can navigate with no navigation model, but it decides only every 3 to 19 s and costs about $0.4 to $1 per episode in API calls.
- Adding a learned policy brings reaction time to about 0.78 s and cuts tokens.
- Train the agent against the harness it will use ([[AIDA-OWMM]]).
- Timing matters in the physical world: the world keeps moving while the model thinks ([[VoLo]], [[NavGPT-3]] runtime, Gemini Live API).

Full argument: [[Robot Navigation - SOTA report 2026-11#Why a model and not just a harness]].
