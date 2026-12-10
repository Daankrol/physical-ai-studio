---
type: concept
aliases:
  - Semantic map
  - Scene graph
  - Spatial memory
tags:
  - robot-navigation/concept
---

# Spatial memory for navigation

How the robot remembers where things are. Needed for "move X to Y" as soon as X or Y is out of view.

| Kind                                | Examples                                                                                                   | Notes                                                                                             |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| Metric map + classic planner        | SLAM + ROS 2 Nav2                                                                                          | What production robots (and the Spot/Stretch SDKs) already have. Reliable geometry, no semantics. |
| Open-vocab semantic voxel/value map | VLMaps, [[VLFM]] value map, [[OK-Robot]] voxel map                                                         | CLIP-style features per voxel, query by text.                                                     |
| 3D scene graph                      | ConceptGraphs, HOV-SG, SayPlan                                                                             | Objects/rooms/floors as nodes; good for LLM planners.                                             |
| Dynamic memory                      | DynaMem, DREAM, BINDER                                                                                     | Updates as objects move.                                                                          |
| Implicit (in the model)             | [[Navigation foundation model]] history window                                                             | Only lasts one episode.                                                                           |
| Agent notes                         | [[Qwen-RobotNav]] evidence notebook, [[NavGPT-3]] numbered nodes + top-down map, [[NavMCP]] memory channel | Text/graph memory kept by the [[Navigation harness]].                                             |

Trend: learned NFMs dropped explicit maps inside the model, and the harness on top brought a map back as a tool ([[NavGPT-3]]'s map + backtrack tools gave the largest single gain in its ablation).
