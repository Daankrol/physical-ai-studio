---
type: hub
tags:
  - robot-navigation
aliases:
  - Robot Navigation MOC
---

# Robot Navigation

Research track on robot navigation for future options. Started from [[Robot navigation research - meeting notes]]. No implementation, research only.

> [!abstract] Start here
> [[Robot Navigation - SOTA report 2026-11]]
> Slides: [[Robot Navigation - SOTA deck 2026-11.pdf]] (editable: `Robot Navigation - SOTA deck 2026-11.pptx`)

Model tracker: ![[Robot Navigation Models.base#All models]]

## Concepts

- [[Vision-and-Language Navigation]]
- [[Object-goal navigation]]
- [[Navigation foundation model]]
- [[Navigation harness]]
- [[Dual-system architecture]]
- [[Visual context budgeting]]
- [[Spatial memory for navigation]]
- [[Open-vocabulary mobile manipulation]]

## Models and systems

Navigation foundation models: [[Qwen-RobotNav]], [[NavGPT VLA]], [[Robostral Navigate]], [[ABot-N1]], [[ABot-N0]], [[OmniNav]], [[InternVLA-N1]], [[NavFoM]], [[Uni-NaVid]], [[NaVILA]], [[AstraNav-World]]

Harness / agentic systems: [[NavGPT-3]], [[NavMCP]], [[Gemini Robotics ER 2]], [[VoLo]], [[AIDA-OWMM]]

Mobile manipulation and VLAs: [[OK-Robot]], [[pi0.5 and pi0.7]], [[Qwen-RobotManip]], [[GR00T N1.7 and N2]]

Zero-shot modular: [[VLFM]]

## Benchmarks

[[R2R-CE]], [[RxR-CE]], [[HM3D ObjectNav]], [[EVT-Bench]], [[Embodied Question Answering]], [[NAVSIM]], [[HomeRobot OVMM]], [[BEHAVIOR-1K]]

## How it fits together

```mermaid
graph TD
    U[User: move X to Y] --> P[Planner LLM / VLM]
    P <--> H[Harness + runtime]
    H <--> M[Spatial memory]
    H --> N[Navigation foundation model]
    H --> V[Manipulation VLA]
    N --> C[Local controller]
    V --> C
```

## Next

- [[Robot Navigation and Physical AI Studio]] (later step)

## Adding a new paper

Put model or system notes in `Models/` with the same frontmatter (`type`, `category`, `org`, `released`, `weights`, `tasks`, benchmark SR fields, `paper`). The base picks them up automatically. Link each new note to at least one concept and one benchmark.
