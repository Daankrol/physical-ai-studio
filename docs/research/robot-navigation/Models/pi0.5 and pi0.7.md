---
type: model
category: vla
org: Physical Intelligence
released: 2025-04-22
weights: open
tasks:
  - Mobile manipulation
project: https://www.pi.website/blog/pi05
tags:
  - robot-navigation/model
---

# pi0.5 and pi0.7

Physical Intelligence's generalist VLAs. Relevant because they do [[Open-vocabulary mobile manipulation|mobile manipulation]] end-to-end, with no separate navigation model.

## π0.5 (Apr 2025)

- Controls a wheeled two-arm mobile manipulator that cleans kitchens and bedrooms in homes that were not in the training data ("clean up the kitchen", 10 to 15 minute tasks).
- Co-trained on about 400 h of mobile robot data plus web data and data from other robots. Predicts a high-level sub-task in language, then low-level actions, in one model.
- Weights released through `openpi`. Already a policy in Physical AI Studio (`policies/pi05`).
- The 2025 [[BEHAVIOR-1K]] challenge winner (26% success, 50 household tasks with navigation + bimanual manipulation) was a modified π0.5.

## π0.7 (Apr 16, 2026)

- "Steerable": follows detailed language coaching. A mobile robot loaded a sweet potato into an air fryer only partly on its own, and much better when a person coached it step by step.
- Compositional and cross-embodiment generalization (laundry folding on a UR5e with no laundry data for that robot).
- Weights: not checked.

Navigation here is short-range, room-scale. For building-scale navigation you still need a [[Navigation foundation model]] or a map-based stack.
