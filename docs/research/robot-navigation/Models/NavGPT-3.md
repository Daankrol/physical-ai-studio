---
type: system
category: nav-harness
org: Adelaide University / Metacognition
released: 2026-10-07
params: planner LLM + 8B VLA
backbone: GPT-6 Astra or Claude Opus 5 + NavGPT VLA
weights: announced
tasks:
  - VLN
  - ObjectNav
  - EQA
r2r_ce_sr: 81.51
rxr_ce_sr: 90.43
hm3d_objnav_sr: 75.3
paper: https://arxiv.org/abs/2610.10787
project: https://metacognitionai.github.io/NavGPT3/
tags:
  - robot-navigation/model
---

# NavGPT-3

"Harnessing Context in a Hierarchical Navigation Runtime." A [[Navigation harness]] plus an OS-like runtime that connects a frontier LLM planner to a trained navigation policy, [[NavGPT VLA]]. Linked in the meeting notes as "meta cognition navGPT3". The authors say they will release all models, code and evaluation records.

Lineage: NavGPT (AAAI 2024) was a zero-shot LLM navigator working from text descriptions of observations. NavGPT-2 (ECCV 2024) trained a VLM with separate language and action heads. NavGPT-3 keeps the two models apart and connects them at the system level.

## Three layers

1. Planner (frontier LLM). Picks the next step and decides when the task is done. It can move the robot itself through tools or delegate to the VLA.
2. Harness. Builds the context, validates and executes tool calls, keeps route state (numbered visited nodes, observed top-down map, annotations), returns evidence (route keyframes, endpoint panorama, status).
3. Runtime. Runs reasoning, acting and monitoring as threads with their own context and permissions. Only one thread holds _motion authority_ at a time. A safety monitor can revoke authority without waiting for the LLM; a route-review thread can interrupt the VLA for a local fix.

Eight tools in four groups:

| Group     | Tools                                                                           |
| --------- | ------------------------------------------------------------------------------- |
| Basic     | `observe_forward`, `observe_panorama`, `navigate_relative`, `terminate_episode` |
| VLA       | `navigate_by_instruction` (hand instruction to NavGPT VLA, get keyframes back)  |
| Map       | `observe_map`                                                                   |
| Backtrack | `navigate_to_node`, `annotate_node`                                             |

The tool definitions and visual prompts were tuned by automated "recursive self-improvement" research loops (early place-graph interface 54% → consolidated 77% on a dev subset).

## Results (full val-unseen)

|                                 | [[R2R-CE]] SR | [[RxR-CE]] SR | RxR nDTW  |
| ------------------------------- | ------------- | ------------- | --------- |
| NavGPT VLA 8B alone             | 76.94         | 82.39         | 76.74     |
| NavGPT-3 + Claude Opus 5        | 79.01         | 84.80         | 75.09     |
| NavGPT-3 + GPT-6 Astra          | **81.51**     | **90.43**     | **78.47** |
| Human followers (RxR, discrete) |               | 90.4          | 77.7      |

First reported human-level result on RxR-CE, at 1 min 22 s per episode versus about 3 min for a human. Also transfers to [[HM3D ObjectNav]] (MP3D 59.2 SR, HM3D v2 75.3 SR / 40.8 SPL on 500-episode subsets) and [[Embodied Question Answering]] (on par with [[NavMCP]]).

## The ablation that answers "why a model and not just a harness"

Table 3, 100 R2R-CE episodes, same 8B VLA. Only the tools change.

| Planner     | VLA | Map | Backtrack | SR     | Tokens/ep | Cost/ep | Reaction |
| ----------- | --- | --- | --------- | ------ | --------- | ------- | -------- |
| VLA only    | ✓   |     |           | 71     | 0         | $0      | 0.78 s   |
| GPT-6 Astra |     |     |           | 72     | 325k      | $0.59   | 3.3 s    |
| GPT-6 Astra |     | ✓   | ✓         | **83** | 191k      | $0.47   | 6.2 s    |
| GPT-6 Astra | ✓   |     |           | 75     | 228k      | $0.47   | 0.78 s   |
| GPT-6 Astra | ✓   | ✓   | ✓         | 82     | 155k      | $0.39   | 0.78 s   |
| Opus 5      |     |     |           | 66     | 721k      | $0.69   | 8.9 s    |
| Opus 5      |     | ✓   | ✓         | 73     | 483k      | $0.99   | 19.3 s   |
| Opus 5      | ✓   | ✓   |           | 81     | 212k      | $0.39   | 0.78 s   |
| Opus 5      | ✓   | ✓   | ✓         | 79     | 186k      | $0.40   | 0.78 s   |

What the authors take from it:

- The harness decides how well the LLM navigates. Bare tools give poor, expensive runs; map + backtrack lift Astra from 72 to 83.
- A strong enough LLM with a good harness can navigate on its own. Astra's tools-only row is the most accurate in the table.
- It only acts once every 3 to 19 s, though. The VLA sets the minimum reaction time to about 0.78 s per step (1 to 2 Hz). That is the argument for having a model.
- Whether the VLA also helps accuracy depends on the LLM: it helps Opus (73 → 76-81 SR, cost $0.99 → $0.35-0.40), not Astra.
- Checking on the VLA more often helps (every 16 steps: 77 → 83 SR) but tokens grow from 179k to 2.3M per episode. They suggest event-triggered review for real robots.

See [[Robot Navigation - SOTA report 2026-11#Why a model and not just a harness]].

## Related

- Same authors as [[Qwen-RobotNav]], [[NavMCP]], [[NavFoM]].
- Pattern: [[Dual-system architecture]], [[Navigation harness]].
- Close cousin in manipulation: [[VoLo]] (VLA as an interruptible tool).
