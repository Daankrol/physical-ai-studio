---
type: benchmark
task: VLN
simulator: Habitat (Matterport3D scenes)
human_sr: 90.4
tags:
  - robot-navigation/benchmark
---

# RxR-CE

Room-across-Room (Ku et al., 2020) in continuous environments. Longer, more detailed, multilingual instructions than [[R2R-CE]]. nDTW measures how closely the path follows the described route. Human followers (English, discrete setting): 90.4 SR, 77.7 nDTW. Task: [[Vision-and-Language Navigation]].

## Leaderboard (val-unseen, Nov 2026)

| Method                     | SR        | SPL       | nDTW      |
| -------------------------- | --------- | --------- | --------- |
| Human                      | 90.4      |           | 77.7      |
| [[NavGPT-3]] (GPT-6 Astra) | **90.43** | **74.31** | **78.47** |
| [[NavGPT-3]] (Opus 5)      | 84.80     | 69.85     | 75.09     |
| [[NavGPT VLA]] 8B          | 82.39     | 70.56     | 76.74     |
| [[NavGPT VLA]] 4B          | 81.41     | 69.86     | 75.79     |
| [[Qwen-RobotNav]] 8B       | 76.5      | 65.7      | 72.5      |
| [[Robostral Navigate]]     | 75.1      | 68.7      |           |
| [[OmniNav]]                | 73.6      | 62.0      |           |
| [[AstraNav-World]]         | 72.9      | 61.5      |           |
| [[ABot-N0]]                | 69.3      | 60.0      |           |
| [[NavFoM]]                 | 64.4      | 56.2      | 65.8      |
| [[NaVILA]]                 | 49.3      | 44.0      |           |

The harness adds more here than on R2R-CE (+8 vs +4.6 points), because longer instructions give the planner more to check the route against.

> [!warning]
> "Human level" compares a continuous-environment agent with humans in the discrete setting. The NavGPT-3 authors note the difference.
