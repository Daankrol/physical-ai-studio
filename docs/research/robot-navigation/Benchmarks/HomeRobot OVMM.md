---
type: benchmark
task: OVMM
tags:
  - robot-navigation/benchmark
---

# HomeRobot OVMM

Meta's Open-Vocabulary Mobile Manipulation benchmark (2023): "move (object) from (start receptacle) to (goal receptacle)" in simulated homes, with a matching real-robot setup on Hello Robot Stretch. Literally the meeting's "move object X to location Y" task. See [[Open-vocabulary mobile manipulation]].

The 2023 NeurIPS challenge baselines (modular heuristic and RL skills) had low full-task success, which is what motivated systems like [[OK-Robot]]. Newer sim benchmarks for the same task family: ManiSkill-HAB (TidyHouse, PrepareGroceries, SetTable), the OWMM episodes used by [[AIDA-OWMM]], and [[BEHAVIOR-1K]].
