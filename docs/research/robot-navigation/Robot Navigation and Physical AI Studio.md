---
type: analysis
status: todo
tags:
  - robot-navigation
  - physical-ai-studio
---

# Robot Navigation and Physical AI Studio

Placeholder for the later step. Not analysed yet; these are only starting observations

## What Studio has today

- Policies: ACT, π0.5 (`pi05`), SmolVLA, MolmoAct2, Cosmos3, XR0, RLDX1, LeRobot wrappers. All manipulation.
- Benchmark gyms: LIBERO, PushT, RoboCasa.
- Data in LeRobot format; export to ONNX / OpenVINO / Torch / ExecuTorch for the Runtime package.
- No navigation policy, no mobile-base action space, no Habitat integration.

## Possible touch points

- [[pi0.5 and pi0.7|π0.5]] is already in Studio and is the base of the [[BEHAVIOR-1K]] winning mobile-manipulation policy.
- RoboCasa is already a gym, and [[NavGPT VLA]] uses RoboCasa robot-navigation demos in its training mix.
- Most [[Navigation foundation model|NFMs]] are a Qwen-VL backbone + small waypoint head, the same shape as VLAs Studio already trains and exports. [[Visual context budgeting]] maps onto export/runtime latency work.
- In Option B of the report the navigation model and the manipulation VLA are separate tools under a [[Navigation harness]]. Studio could own training and export of both.

## Questions for later

- [ ] Waypoint/velocity action space in LeRobot format? How do VLN-CE datasets (Habitat) convert?
- [ ] Add a Habitat-based benchmark gym (R2R-CE, ObjectNav), or start with RoboCasa navigation?
- [ ] Fine-tune an open NFM ([[OmniNav]], [[InternVLA-N1]]) as a new policy family?
- [ ] Where does the harness live: Studio, Runtime, or outside both?
- [ ] On-device targets: Qwen-RobotNav runs at 5.1 Hz on Jetson Thor. What do we get on Intel hardware with OpenVINO?
