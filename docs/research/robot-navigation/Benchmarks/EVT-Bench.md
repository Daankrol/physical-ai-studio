---
type: benchmark
task: Tracking
tags:
  - robot-navigation/benchmark
---

# EVT-Bench

Embodied visual tracking: follow a moving person, including with distractors. Metrics: tracking rate (TR), collision rate (CR), success (SR).

| Method               | TR       | CR       | SR       |
| -------------------- | -------- | -------- | -------- |
| [[Qwen-RobotNav]] 4B | **90.0** | 6.40     | 77.4     |
| [[Qwen-RobotNav]] 8B | 89.7     | 5.70     | 78.6     |
| [[ABot-N0]]          | 87.6     | 8.54     | **86.9** |
| TrackVLA++           | 81.0     | **2.10** | 86.0     |
| [[NavFoM]]           | 80.5     |          | 85.0     |

Relevant for "follow me" or "bring this to that person" style tasks.
