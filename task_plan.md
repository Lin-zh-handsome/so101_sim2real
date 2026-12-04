# SO-ARM101: P1 accepted; P2 expert controller

## Objective
Build and actually validate an independent MuJoCo/Gymnasium pick-and-place environment. P1 was accepted; P2 is now authorized. Stop after P2 and await P3 authorization.

## Frozen requirements
25 mm cube (now black by the user's P2 appearance request); fixed green target; overhead and wrist RGB; six absolute joint positions in radians; 20 Hz control; 0.005 s physics; sparse stable-and-released success; default 128x128. All code and artifacts stay on this server under /home/hanjinwei/p1/so101_sim2real. No training or demonstration dataset collection.

## Phases
1. Server, upstream model, license, isolated dependencies — complete
2. Scene, cameras, named joint/action interface, Gymnasium environment — complete
3. Physical reachability, collision and reward validation, >=50 resets — complete
4. Screenshots, motion video, workspace plot, README and P1_REPORT — complete
5. GitHub source delivery and final P1 handoff — complete

## Resource policy
Use one GPU for rendering, CPU for physics. Do not touch other users' jobs or environments. No training in P1. Routine long-running training/evaluation checks are hourly; handle completion/failure immediately.

## Errors and resolutions
System python3 lacks ensurepip; use the existing Conda Python to create the project-only virtual environment.

- The first Conda venv attempt reused the partial system-python symlink; recreate this project-only venv with --clear --copies.

- GitHub whole-repository recursive tree download ended with IncompleteRead; fetch only the SO101 directory through targeted contents endpoints.

- Direct external downloads were slow; use a task-only SSH proxy tunnel for dependency/model transfer. Only this project's download processes were restarted.

- Network constraint: server-origin downloads only; local reverse proxy disabled at user request.

## Final state
P1 accepted. P2 implementation and final validation are complete and published; awaiting project-lead review before P3. Final appearance is white housing, black motors/cube, and top image rotated clockwise 90 degrees. All runs have finished; no training or formal dataset collection is running. Media stay server-side, with only explicitly requested small viewing copies transferred.

- Final documentation push: Git's default push rejected the local codex branch / remote main name mismatch; use the explicit destination `git push origin HEAD:main`. Source and report were already published successfully.

## Requested appearance update — 2026-12-04
6. White robot housing, original black motors; regenerate the dual-camera screenshots/video — complete

## P2 phases — authorized 2026-12-04
7. Orientation-aware grasp IK and physical development trajectories — complete
8. Finite-state expert, whole-path/contact monitoring and true-lift/drop metrics — complete
9. Frozen independent 100-seed acceptance and P1 regression — complete
10. Representative success/failure videos, CSV and P2_REPORT.md — complete
11. Publish source and lightweight numerical records, stop before P3 — complete

## P2 protocol
- Keep the original spawn rectangle, cube yaw distribution, reward, physical parameters, 20 Hz actions, cameras and 20 s budget.
- Every executed expert action must use env.step; no physical-state/object edits, attachments or direct actuator stepping.
- Development seeds 0–19 and 100–119. Frozen independent acceptance seeds 31000–31099; do not tune on these seeds. If acceptance causes a controller revision, use a newly frozen independent 100-seed block for the final acceptance.
- True success: physical bilateral grasp with >=20 mm cube-bottom clearance for >=0.20 s, transport without an unintentional drop, release and withdrawal, and original environment success within 400 steps; no numerical failure or severe robot/table/self collision.
- All network downloads and pushes use server networking. No local proxy. Single rendering GPU; no training or formal demonstration data collection.
