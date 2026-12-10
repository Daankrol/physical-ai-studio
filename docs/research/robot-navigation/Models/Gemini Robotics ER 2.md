---
type: model
category: embodied-reasoning
org: Google DeepMind
released: 2026-07-30
weights: api
tasks:
  - Orchestration
  - Mobile manipulation
project: https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-robotics-er-2/
tags:
  - robot-navigation/model
---

# Gemini Robotics ER 2

Google DeepMind's embodied-reasoning model, released with Gemini Robotics 2 (their VLA for whole-body control, closed). ER 2 is the "brain": it plans multi-step tasks and hands motor execution to a lower-level VLA or to robot APIs that developers declare as tools. It is the clearest off-the-shelf product for the [[Navigation harness|harness]] approach.

- Public via the Gemini API and AI Studio (preview).
- Developers declare VLAs or navigation APIs as tools and stream video/audio/text in.
- Runs on the Gemini Live API (bidirectional streaming) so it can keep thinking while the robot acts, without stop-and-think pauses.
- Watches the video feed to track task progress and detect completion: 57.4% on 5-level progress classification, 91.3% moment-finding accuracy (0.96 s mean error).
- Multi-robot collaboration.

> [!example] Move object X to location Y
> Demo: ER 2 orchestrates the Boston Dynamics Spot SDK (navigation + arm) to fetch a popcorn snack on a spoken command. Code: `google-gemini/robotics-samples/live-api`. This is the [[Robot Navigation - SOTA report 2026-11#Option A modular harness on a classic stack|Option A]] stack: LLM on top, vendor navigation API below.

Predecessors: Gemini Robotics 1.5 / ER 1.5 (Sep 2025), ER 1.6.
