# Wider task distribution

Objective: enlarge the cube initial-position distribution using an independently verified configuration; retain previous task and P4 artifacts.

1. Inspect actual expert constraints and define diagnostic envelope — complete
2. Map physical full-task success at interior/boundary positions and multiple yaws — complete
3. Freeze a larger uniform rectangle that contains the original range — complete
4. Verify independent100 random episodes, boundaries and RGB visibility — complete
5. Publish new config, workspace map, per-episode evidence and report — complete

Keep fixed target, cube/robot appearance, balanced lighting, camera pose, physical parameters,20Hz control and original strict success criteria. Every expert motion uses env.step. Default one GPU total: share current P4 GPU1; do not use GPU0 which has other activity. No new formal dataset collection, retraining, or RL in this request.

Diagnostic envelope target: X[0.13,0.29]m, Y[-0.13,0.06]m; actual final boundaries determined by full physical path validation. Original X[0.18,0.25],Y[-0.07,0.015]. Cube yaw remains uniform[-pi,pi].
