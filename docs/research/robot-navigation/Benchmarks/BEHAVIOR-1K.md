---
type: benchmark
task: OVMM
simulator: OmniGibson (Isaac Sim)
tags:
  - robot-navigation/benchmark
---

# BEHAVIOR-1K

Stanford's household benchmark. The 2025 challenge (NeurIPS) used 50 full-length tasks from the 1,000-activity set (rearrangement, cooking, cleaning, installing) in house-scale scenes, with 10,000 teleoperated demonstrations (1,200+ h). It needs navigation, bimanual manipulation and long-horizon decisions in one policy. Ranked by Q-score (partial credit for sub-goals).

Winner: an end-to-end policy built on [[pi0.5 and pi0.7|π0.5]] (openpi) with correlated noise for flow matching and per-task embeddings instead of the language model. 26% success on public and private sets. Open-sourced (`IliaLarchenko/behavior-1k-solution`).

Shows how far end-to-end mobile manipulation still is from reliable: about one task in four.
