---
type: benchmark
task: EQA
aliases:
  - EQA
  - HM-EQA
  - EXPRESS-Bench
tags:
  - robot-navigation/benchmark
---

# Embodied Question Answering

The robot must explore to answer a question ("is the stove turned off?", "was a green umbrella left at the coffee shop?"). Tests whether the agent knows what evidence to look for and when it has enough. The task where a [[Navigation harness]] helps most.

Benchmarks: HM-EQA, MT-HM3D (multi-target), EXPRESS-Bench (LLM-judged score + path efficiency).

| System                                           | HM-EQA acc | MT-HM3D acc | EXPRESS score |
| ------------------------------------------------ | ---------- | ----------- | ------------- |
| [[NavGPT-3]]                                     | **77.38**  | **55.27**   | **80.43**     |
| [[NavMCP]] (Qwen3.6-Plus + [[Qwen-RobotNav]] 8B) | 76.7       | 54.4        | 79.27         |
| FAST-EQA                                         | 69.2       | 50.5        | 68.7          |
| Graph-EQA                                        | 63.5       | 45.6        |               |
| Memory-EQA                                       | 61.4       | 43.1        |               |
| Explore-EQA                                      | 58.4       | 36.2        |               |

All top entries are harness + navigation-model systems.
