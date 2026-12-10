---
type: benchmark
task: VLN
simulator: Habitat (Matterport3D scenes)
human_sr:
tags:
  - robot-navigation/benchmark
---

# R2R-CE

Room-to-Room in Continuous Environments (Krantz et al., 2020). English route instructions in Matterport3D homes, run in Habitat with continuous motion. The main number is SR on val-unseen (stop within 3 m of the goal); SPL also rewards short paths. Task: [[Vision-and-Language Navigation]].

## Leaderboard (val-unseen, Nov 2026)

| Method                     | Size          | SR        | SPL      |
| -------------------------- | ------------- | --------- | -------- |
| [[NavGPT-3]] (GPT-6 Astra) | LLM + 8B      | **81.51** | 70.42    |
| [[NavGPT-3]] (Opus 5)      | LLM + 8B      | 79.01     | 70.16    |
| [[Robostral Navigate]]     | 8B, 1 RGB cam | 77.4      | **74.2** |
| [[NavGPT VLA]]             | 8B            | 76.94     | 70.61    |
| [[NavGPT VLA]]             | 4B            | 74.33     | 68.13    |
| [[Qwen-RobotNav]]          | 8B            | 72.1      | 66.6     |
| [[OmniNav]]                | 3B            | 69.5      | 66.1     |
| [[AstraNav-World]]         | 3B+5B         | 67.9      | 65.4     |
| [[ABot-N0]]                | 4B            | 66.4      | 63.9     |
| [[NavFoM]]                 | 7B            | 61.7      | 55.3     |
| [[NaVILA]]                 |               | 54.0      | 49.0     |

Numbers taken from the [[NavGPT-3]] and [[Qwen-RobotNav]] papers; all self-reported. Sensor setups differ (single camera vs four views vs depth), which the SR column hides.
