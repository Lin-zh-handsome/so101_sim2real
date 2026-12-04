# Findings

Original random-position area is59.5cm^2. Proposed diagnostic envelope is304cm^2 (5.11times). Original top camera geometry covers this envelope at table height; actual rendered visibility and robot occlusion still need checking. P4 is running on GPU1; use the same card for short rendering checks, no training changes.

- Diagnostic5x5x3-yaw full physical map completed:69/75 strict successes; all69 also passed phase-independent criteria. No numeric failure, severe executed collision or drop. Six failures occurred during grasp planning/pregrasp;72/75 initial objects visible in at least one camera. Do not adopt the entire diagnostic box without resolving its unsupported boundary cases.

- Diagnostic failures: X13cm,Y1.25cm had pregrasp-path collision and full initial-camera occlusion; X29cm with negativeY approached unreachable downward grasp/pregrasp poses. Select X17-27cm,Y-12-6cm for explicit boundary validation:180cm^2,3.025times original, contains the entire old rectangle.

- Proposed rectangle passed54/54 full boundary/center trajectories at6 non-equivalent cube yaws. Independent physical monitor also54/54; all54 visible in at least one camera, no drop/numeric/severe collision. Config frozen as configs/task_wide_v2.yaml before independent72000-72099 acceptance.

- Independent acceptance completed100/100 strict expert and phase-independent successes after freeze. All100 initial cubes visible in at least one camera; top69,wrist100. Combined boundary/random154/154 successes, zero drops/numerics/severe collision. Expanded area3.0252times, no learning-policy result asserted.
