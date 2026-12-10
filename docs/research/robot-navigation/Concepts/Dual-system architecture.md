---
type: concept
aliases:
  - Slow-fast architecture
  - System 1 / System 2
tags:
  - robot-navigation/concept
---

# Dual-system architecture

Split a robot policy into a slow reasoner (large VLM, low rate, plans or picks a goal) and a fast executor (small model, runs at control rate, follows the goal and avoids obstacles). They usually run asynchronously, so control continues while the reasoner thinks.

Where the interface sits varies:

| System                    | Slow side outputs                              | Fast side                           |
| ------------------------- | ---------------------------------------------- | ----------------------------------- |
| [[NaVILA]]                | language actions ("move forward 75 cm")        | RL locomotion policy                |
| [[InternVLA-N1]]          | pixel goal / latent plan                       | NavDP diffusion policy              |
| [[ABot-N1]]               | CoT + target and affordance pixels             | 2B VLM action expert                |
| [[OmniNav]]               | slow-fast collaboration                        | flow-matching head                  |
| [[NavGPT-3]]              | sub-instructions and tool calls (frontier LLM) | [[NavGPT VLA]] 8B                   |
| [[Qwen-RobotNav]] agentic | sub-goal + task mode + context config          | Qwen-RobotNav                       |
| [[Gemini Robotics ER 2]]  | tool calls                                     | Gemini Robotics 2 VLA or robot APIs |

The [[Navigation harness]] systems are the same pattern taken one level up: the "slow system" is a general frontier LLM instead of a trained navigation reasoner.

Same pattern exists in manipulation (π0.5's high-level sub-task prediction, GR00T's System 1/2, Figure Helix).
