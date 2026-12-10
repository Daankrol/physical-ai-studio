---
type: benchmark
task: Driving
tags:
  - robot-navigation/benchmark
---

# NAVSIM

Autonomous-driving benchmark scored with PDMS (combines no-collision, drivable area, time-to-collision, comfort, ego progress).

[[Qwen-RobotNav]] 4B: 91.4 PDMS, ahead of driving-specific models (ReflectDrive 91.1, ReCogDrive 90.8, AutoVLA 89.1) and [[NavFoM]] (84.3).

Only here because the unified navigation models now train on driving data too ([[NavGPT VLA]] uses OpenScene and nuScenes for cross-embodiment coverage). Not relevant for indoor "move X to Y".
