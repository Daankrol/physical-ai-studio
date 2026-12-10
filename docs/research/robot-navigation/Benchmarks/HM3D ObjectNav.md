---
type: benchmark
task: ObjectNav
simulator: Habitat (HM3D / MP3D scenes)
tags:
  - robot-navigation/benchmark
---

# HM3D ObjectNav

[[Object-goal navigation]] in Habitat-Matterport 3D scenes. HM3D v2 uses six large categories (chair, bed, plant, toilet, TV, sofa); MP3D uses 21 including small ones (cushion, towel, picture). HM3D-OVON is the open-vocabulary version.

| Method                                              | Input | HM3D SR  | HM3D SPL |
| --------------------------------------------------- | ----- | -------- | -------- |
| [[Qwen-RobotNav]] 4B                                | RGB   | **75.6** | 30.6     |
| [[NavGPT-3]] (Opus 5, 500-ep subset, stricter stop) | RGB   | 75.3     | **40.8** |
| [[Uni-NaVid]]                                       | RGB   | 73.7     | 37.1     |
| CogNav                                              | RGB-D | 72.5     | 26.2     |
| [[Qwen-RobotNav]] 8B                                | RGB   | 71.2     | 33.0     |
| WMNav                                               | RGB-D | 58.1     | 31.2     |
| SG-Nav                                              | RGB-D | 54.0     | 24.9     |
| [[VLFM]]                                            | RGB-D | 52.5     | 30.4     |

Mixed versions: older methods report HM3D v1, newer ones v2. HM3D v2 is close to saturated on success (about 3 in 4 episodes); MP3D still separates methods ([[NavGPT-3]] 59.2 vs Qwen-RobotNav 4B 52.2 SR).
