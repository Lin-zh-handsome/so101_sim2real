# P1: SO-ARM101 manipulation simulation

## Objective
Build and actually validate an independent MuJoCo/Gymnasium pick-and-place environment. Stop after P1; P2 requires the project lead's next instruction.

## Frozen requirements
25 mm red cube; fixed green target; overhead and wrist RGB; six absolute joint positions in radians; 20 Hz control; 0.005 s physics; sparse stable-and-released success; default 128x128. All code and artifacts stay on this server under /home/hanjinwei/p1/so101_sim2real. No training or demonstration dataset collection.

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
P1 complete and stopped. Source and P1_REPORT.md published on the main branch of https://github.com/Lin-zh-handsome/so101_sim2real . Screenshots, video, workspace figure and test records remain on this server under artifacts/. No training or P2 work is running.

- Final documentation push: Git's default push rejected the local codex branch / remote main name mismatch; use the explicit destination `git push origin HEAD:main`. Source and report were already published successfully.

## Requested appearance update — 2026-12-04
6. White robot housing, original black motors; regenerate the dual-camera screenshots/video — complete
