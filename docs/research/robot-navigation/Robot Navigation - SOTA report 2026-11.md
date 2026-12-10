---
type: report
date: 2026-11-05
status: draft
tags:
  - robot-navigation
  - report
---

# Robot Navigation - SOTA report 2026-11

Research only, no implementation. Answers the questions from [[Robot navigation research - meeting notes]]. Hub: [[Robot Navigation]]. All models are tracked in [[Robot Navigation Models.base]].

> [!abstract] Summary
> Navigation has moved to VLM-based [[Navigation foundation model|navigation foundation models]] (NFMs) that output waypoints from camera images, with a frontier LLM in a [[Navigation harness]] on top. That combination reached human level on the hardest instruction-following benchmark in October 2026 ([[NavGPT-3]], 90.4 SR on [[RxR-CE]]). For "move object X to location Y" you need four pieces: a planner LLM, spatial memory, a navigation policy, and a manipulation policy. The harness alone is not enough because an LLM decides every 3 to 19 s. A navigation model reacts in under a second, runs on the robot, and costs nothing per call.

## State of the art

### Task families

| Task                                    | Question it answers  | Benchmark                           | Best (Nov 2026)                                       |
| --------------------------------------- | -------------------- | ----------------------------------- | ----------------------------------------------------- |
| [[Vision-and-Language Navigation]]      | "follow this route"  | [[R2R-CE]], [[RxR-CE]]              | NavGPT-3: 81.5 / 90.4 SR                              |
| [[Object-goal navigation]]              | "find a chair"       | [[HM3D ObjectNav]]                  | about 75 SR on HM3D v2 (Qwen-RobotNav, NavGPT-3)      |
| Target tracking                         | "follow that person" | [[EVT-Bench]]                       | Qwen-RobotNav 90.0 TR                                 |
| [[Embodied Question Answering]]         | "is the stove off?"  | HM-EQA, EXPRESS                     | NavGPT-3, NavMCP (~77 acc)                            |
| [[Open-vocabulary mobile manipulation]] | "move X to Y"        | [[HomeRobot OVMM]], [[BEHAVIOR-1K]] | far from solved: 26% (BEHAVIOR), 38-58% in real homes |

Navigation alone is close to solved in simulation. Mobile manipulation is not.

### Three generations of approach

1. Modular, zero-shot (2023-2024). A map plus foundation models used as scorers or detectors, with a classic planner. [[VLFM]], [[OK-Robot]], VLMaps, scene graphs. No robot training data, needs depth and odometry, about 50% ObjectNav SR.
2. Navigation VLAs (2024-2025). Fine-tune a VLM to output waypoints directly from RGB. [[NaVILA]], [[Uni-NaVid]], [[NavFoM]], StreamVLN. One model for several tasks and robots.
3. Agentic NFM systems (2026). A stronger and broader NFM ([[Qwen-RobotNav]], [[NavGPT VLA]], [[Robostral Navigate]], [[ABot-N1]], [[OmniNav]], [[InternVLA-N1]]), often with a [[Dual-system architecture|slow-fast split]], called as a tool by a frontier LLM inside a harness ([[NavGPT-3]], [[NavMCP]], Qwen-RobotNav agentic mode).

### What changed in 2026

- Big labs entered. Alibaba (Qwen-Robot Suite, AMAP's ABot), Mistral (Robostral Navigate), Google DeepMind ([[Gemini Robotics ER 2]]), NVIDIA ([[GR00T N1.7 and N2]]).
- The NFM became a tool. Qwen-RobotNav exposes task mode and context settings as call arguments, which the Qwen blog compares to MCP. [[Visual context budgeting]] is now a design axis of its own.
- Harness engineering became a research topic. [[NavGPT-3]] tunes its tools with automated self-improvement loops and ablates each tool group. [[AIDA-OWMM]] trains the agent through the exact harness it deploys with.
- RGB-only caught up with depth. Qwen-RobotNav beats depth-based ObjectNav methods with RGB; Robostral uses a single camera and was trained only in simulation.
- Sim data at scale: 8M ([[NavFoM]]) → 15.6M ([[Qwen-RobotNav]]) → 19.3M ([[NavGPT VLA]]) → 30M ([[ABot-N1]]) samples, plus generated video turned into trajectories.
- World models are starting to appear ([[AstraNav-World]], GR00T N2).

### Leaderboard snapshot

See [[R2R-CE]] and [[RxR-CE]] for full tables.

| System                     | Type             | R2R-CE SR | RxR-CE SR | Weights   |
| -------------------------- | ---------------- | --------- | --------- | --------- |
| [[NavGPT-3]] (GPT-6 Astra) | harness + 8B VLA | 81.5      | 90.4      | announced |
| [[NavGPT VLA]] 8B          | NFM              | 76.9      | 82.4      | announced |
| [[Robostral Navigate]]     | NFM, 1 camera    | 77.4      | 75.1      | closed    |
| [[Qwen-RobotNav]] 8B       | NFM              | 72.1      | 76.5      | closed    |
| [[OmniNav]] 3B             | NFM              | 69.5      | 73.6      | open      |
| [[NavFoM]] 7B              | NFM              | 61.7      | 64.4      | unclear   |

The best open-weight option I could confirm is [[OmniNav]], with [[InternVLA-N1]] as the most complete open training framework. If NavGPT-3 releases as promised, it moves to the top of the open list.

## What you need for "move object X to location Y"

The task chains six steps: understand the request, find X, navigate to X, pick it, navigate to Y and find the exact spot, place it and check it worked. See [[Open-vocabulary mobile manipulation]].

Whatever the approach, the system needs these components:

| Component                                         | Job                                                              | Options                                                                                 |
| ------------------------------------------------- | ---------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| Planner / orchestrator                            | split the task, choose tools, check progress, recover            | frontier LLM/VLM (GPT, Claude, Qwen-Plus, [[Gemini Robotics ER 2]])                     |
| Harness + runtime                                 | context, tools, state, safety interrupts, who may move the robot | custom ([[NavGPT-3]] design), Gemini Live API, ROS 2 actions                            |
| [[Spatial memory for navigation\|Spatial memory]] | where X and Y are, what was already searched                     | metric map + semantic layer, scene graph, harness notes                                 |
| Navigation policy                                 | reach a place or object safely, reactively                       | NFM ([[Qwen-RobotNav]], [[OmniNav]], ...) or classic Nav2 / vendor SDK                  |
| Manipulation policy                               | pick and place                                                   | VLA ([[pi0.5 and pi0.7\|π0.5]], [[Qwen-RobotManip]], GR00T) or grasp planner (AnyGrasp) |
| Low-level control                                 | velocities, joints, obstacle avoidance                           | robot's local planner / locomotion controller                                           |

### Option A modular harness on a classic stack

LLM orchestrator + SLAM map with a semantic layer + Nav2 or vendor nav API + open-vocab detector + grasp planner or a pick/place VLA.

Examples: [[Gemini Robotics ER 2]] driving Spot's navigation and arm APIs to fetch a snack; [[OK-Robot]] (58.5% in 10 real homes, zero-shot).

Good: works today, no navigation training, predictable geometry and safety from a mature nav stack. Bad: needs a pre-built map and depth/LiDAR, struggles with instructions that describe a route, and errors pile up across many hand-built modules.

### Option B harness + navigation model + manipulation VLA

LLM planner in a harness calls an NFM for "go to the kitchen counter" or "find the red mug" and a manipulation VLA for "pick the mug". This is the [[NavGPT-3]] / [[Qwen-RobotNav]] / [[VoLo]] pattern, and the direction the field is heading.

Good: best navigation results, RGB-only, handles free-form language and exploration of unmapped spaces, the planner can inspect evidence and recover. Bad: the strongest NFMs are closed (Qwen, Mistral) or not yet released (NavGPT-3). Nobody has published a full pick-and-place system built this way, and the handover between navigation and manipulation (base placement so the arm can reach) is still open.

### Option C end-to-end VLA

One VLA does both navigation and manipulation ([[pi0.5 and pi0.7|π0.5]], the [[BEHAVIOR-1K]] winner).

Good: one model, smooth whole-body behavior. Bad: works at room scale only, needs lots of teleoperated mobile-manipulation data, and the best benchmark result is 26%.

### Recommendation

For a product-like demo now, take Option A with a VLA for the manipulation step. For research, and for the place Physical AI Studio could contribute, take Option B. It is where all the 2026 results point, and its parts (NFM, manipulation VLA, harness) can be trained, exported and swapped independently.

## Why a model and not just a harness

The meeting note asked why Qwen built a navigation model at all instead of only a harness around an LLM. The best evidence is the [[NavGPT-3]] ablation (Table 3, 100 R2R-CE episodes):

| Setup                                        | SR     | Reaction time | Cost / episode |
| -------------------------------------------- | ------ | ------------- | -------------- |
| NavGPT VLA alone                             | 71     | 0.78 s        | $0 (local)     |
| GPT-6 Astra, basic tools only                | 72     | 3.3 s         | $0.59          |
| GPT-6 Astra + map + backtrack (harness only) | **83** | 6.2 s         | $0.47          |
| GPT-6 Astra + map + backtrack + VLA          | 82     | **0.78 s**    | **$0.39**      |
| Opus 5 + map + backtrack (harness only)      | 73     | 19.3 s        | $0.99          |
| Opus 5 + VLA + map                           | 81     | 0.78 s        | $0.39          |

With good tools, a top LLM can navigate on its own: the harness-only Astra run is the most accurate row in the table. So the case for a model is not accuracy. It rests on:

1. Reaction time. An LLM acts every 3 to 19 s. The world does not pause while it thinks: people walk into the path, the robot keeps moving past its last decision. The navigation model gives about 1 to 2 Hz on a server, and [[Qwen-RobotNav]] runs at 5.1 Hz on a Jetson Thor on the robot. The NavGPT-3 runtime adds a safety thread that can stop motion without waiting for the LLM.
2. Cost and connectivity. Harness-only runs use 190k to 720k tokens per episode on a cloud API. A local model costs nothing per step and works without a network.
3. Weaker or cheaper planners need it. With Opus 5, adding the VLA raised success (73 → 81) and cut cost by more than half. Only the strongest LLM matched it alone.
4. Different tasks need different perception. Instruction following needs long memory, tracking needs the last few frames, search switches between the two. Qwen-RobotNav builds this into the model as call arguments, which a generic LLM does not have.
5. Real-world robustness. In one real-robot evaluation (Wang et al., TASE 2026), a monolithic RGB-only VLN model dropped from 61% in simulation to 22% on the robot. A hierarchical system held 51%. Low-level control needs to be trained on closed-loop motion data.

The reverse also holds, which is why every 2026 SOTA system has both parts. A navigation model alone drifts on long instructions, has no memory between calls, and cannot decide what evidence to look for. The harness added +4.6 SR on R2R-CE and +8 on RxR-CE in NavGPT-3, and [[NavMCP]] gained 14.9 points on HM-EQA from the harness design alone.

Short version: the LLM decides what to do and checks the result. The model moves the robot.

## Caveats

- All benchmark numbers are self-reported, in Habitat simulation, mostly on Matterport scenes. Sensor setups differ between rows.
- ObjectNav tables mix HM3D v1 and v2, and NavGPT-3 used 500-episode subsets.
- "Human level" on RxR-CE compares against humans in the discrete setting.
- NavGPT-3's best planners (GPT-6 Astra, Claude Opus 5) are closed and paid.
- Real-world results are demos on Unitree Go2 / Spot / Stretch with small trial counts.
- I did not check licenses of the open checkpoints.

## Open questions and next steps

- [ ] Physical AI Studio fit, as a later step: [[Robot Navigation and Physical AI Studio]].
- [ ] Watch for the NavGPT-3 / NavGPT VLA release; it would be the strongest open NFM.
- [ ] Check licenses and real availability of [[OmniNav]], [[InternVLA-N1]], [[NavFoM]], [[ABot-N1]] weights.
- [ ] Find out whether anyone has published Option B end to end for pick-and-place (NFM + manipulation VLA + harness).
- [ ] Look at which robot platform we would target (wheeled base + arm, quadruped + arm), since that decides Option A vs B.

## Sources

- Qwen-RobotNav blog: https://qwen.ai/blog?id=qwen-robotnav, report: https://arxiv.org/abs/2606.18112
- NavGPT-3: https://metacognitionai.github.io/NavGPT3/, https://arxiv.org/abs/2610.10787
- NavMCP: https://arxiv.org/abs/2608.30396
- Robostral Navigate: https://mistral.ai/news/robostral-navigate/
- ABot-N1: https://arxiv.org/abs/2607.10383
- Gemini Robotics ER 2: https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-robotics-er-2/
- VLN survey with real-world evaluation: https://arxiv.org/abs/2607.09792
- AIDA-OWMM: https://arxiv.org/abs/2610.15572
- VoLo: https://arxiv.org/abs/2606.07723
- Per-model links are in each model note.
