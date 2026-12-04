# SO-ARM101: P1/P2 accepted; P3 demonstration collection

## Objective
Build and actually validate an independent MuJoCo/Gymnasium pick-and-place environment. P1 and P2 were accepted. P3 collection is now authorized. Stop after P3 and await P4 authorization.

## Frozen requirements
25 mm cube (now black by the user's P2 appearance request); fixed green target; overhead and wrist RGB; six absolute joint positions in radians; 20 Hz control; 0.005 s physics; sparse stable-and-released success; default 128x128. All code and artifacts stay on this server under /home/hanjinwei/p1/so101_sim2real. P3 demonstration collection is authorized; no policy training.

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
P1 and P2 accepted. P3 completed and published; awaiting project-lead review before P4. Formal HDF5 on server contains 180 train +20 validation strict-success episodes, 27,763 actions and 27,963 observations. Full integrity and 10 stored-action replays passed. One native-process interruption was recovered and documented. No collection or training remains running. Large data stay server-side.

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

## P3 phases — authorized 2026-12-04
12. Freeze schema/seeds, add pre-step recording and HDF5 dependency — complete
13. Collect 10 pilot successes; full integrity and action replay checks — complete
14. Commit collection code; collect 180 train + 20 validation successful episodes — complete
15. Validate all data, randomly replay 10 formal episodes, statistics and sample images — complete
16. P3_REPORT, manifest, GitHub source/numerics/samples; stop before P4 — complete

## P3 frozen protocol
- Keep P2 expert.py and control strategy unchanged. Record using an environment wrapper: observe/capture o_t before env.step, read actual clipped data.ctrl as action, append o_(t+1) after step. T actions, T+1 observations.
- Images 128x128 RGB uint8; robot observations float32; action labels float64 radians to preserve the exact actuator commands for replay; timestamps float64 seconds.
- Pilot primary seeds 50000–50009, reserves 50010–50019, target 10 successes.
- Train primary seeds 51000–51179, reserves 51180–51249, target 180 successes.
- Validation primary seeds 52000–52019, reserves 52020–52049, target 20 successes.
- Future closed-loop test seeds 53000–53099 are reserved and will not be executed in P3. All pools are disjoint from P2 acceptance 31000–31099 and debugging seeds.
- Only P2 strict successes enter HDF5; record every attempt/failure. Pilot stays separate from the 200 formal episodes.
- Formal replay sample: stratified random 9 train + 1 validation episodes, selection RNG seed 54000 fixed before collection. Execute stored actions, compare all robot states, cube diagnostics, timestamps, rewards/done flags and RGB frames.
- All external networking and data operations stay on the server; one render GPU. Publish only source, manifests, light statistics and requested sample screenshots. No policy network training or DSRL.

- Pilot replay: all 10 episodes succeeded and all robot/cube states, timestamps and reward/done signals matched exactly. A strict pixel-equality check flagged one episode: four channel values differed by 1/255 after replay auto-selected GPU 0 instead of capture GPU 1. Diagnose on the capture device before formal collection.

- Full same-device pilot replay still had two channel values differ by 1/255 in one episode, with all physical states exactly equal. Do not enforce unnecessary bitwise render identity: retain strict state/time/signal checks and fix an explicit image-quality tolerance (max 1 LSB, mean 1e-5 LSB) before formal data collection. Preserve measured differences and previous reports.

- First formal single-process collection terminated with native SIGSEGV after 112 completed logged attempts. Preserve formal_v1 and its interruption record; use bounded 20-episode worker processes, then merge the successful shards into formal_v2. Expert policy, scene, seed pools and acceptance thresholds unchanged.

## Requested visual follow-up — top-camera glare
17. Diagnose lighting, create optional matte/soft-light profile, render comparison on a stored successful trajectory — complete
- Keep the P3 default configuration and existing 200-episode dataset as recorded; evaluate the new appearance in a separate preview configuration.

18. User refinement: retain moderate natural highlights, reduce overexposure; compare prior full-matte profile against balanced soft-gloss preview — complete

## P3 recollection — user selected right-side soft-gloss profile, 2026-12-04
19. Promote selected lighting to a named collection config and pass it explicitly through collection workers/replay snapshots — complete
20. Collect/check 10 separate pilot episodes under selected lighting — complete
21. Fresh collection of 180 train +20 validation episodes in <=20-episode processes, two workers on one GPU — complete
22. Full integrity checks, 10 stored-action replays and distribution/sample outputs — complete
23. Update canonical P3 report/progress and push lightweight delivery to GitHub; stop before P4 — complete
- Preserve old formal_v2 dataset and previous results. New collection reuses predeclared seed pools for matched comparison; no expert/physics/camera/spawn changes. Every image is freshly observed during env.step execution.
- Use configs/p3_soft_gloss.yaml explicitly. Leave legacy p1.yaml available so old manifests retain their recorded appearance; support optional lighting sections when loading a saved full config.

## Requested P3 report samples — 2026-12-04
24. Replay two saved soft-gloss successes and record the established top/wrist/side video format with Chinese captions — complete
25. Decode complete videos, retain server originals and deliver only two requested compact viewing copies — complete
- Select seed 51000 (negative Y) and 51003 (positive Y), with different object yaw. Replay stored actions from formal_soft_gloss_v1; no new data collection or training.
- Local delivery of these two videos is explicitly requested for presentation.
- Tool note: server rg is unavailable; use Python file listing for this task.

## P4 baseline — authorized 2026-12-04
26. Resolve dataset choice, retrieve official source, prepare isolated dependencies — complete
27. Episode-safe dataset windows, training-only normalization and official CNN/U-Net integration — complete
28. Phase-independent physical evaluator and resumable train/evaluation scheduling — complete
29. Required data/forward/minibatch-overfit/closed-loop interface checks — complete
30. Seed0 training: 250 epochs; EMA evaluation at 50/100/150/200/250 on 53000-53049 — in_progress
31. Loss/closed-loop curves, per-episode records, videos, P4_REPORT and lightweight publication — pending
- Two ResNet18 encoders; Conditional 1D U-Net; DDPM100; observation/prediction/action horizons2/16/8; batch64; learning rate1e-4.
- Actions begin at prediction index1 for a two-observation window; keep complete-episode split and fit normalization only on training data.
- Dataset confirmed by user: latest formal_soft_gloss_v1. Use its exact environment config and 180/20 episode split.
- Default one GPU; all network/artifacts on server. Routine training checks hourly; handle actual completion/errors promptly.
- Initial combined setup command was automatically rejected before execution. Split setup into scoped source retrieval and project planning operations.

- Preflight data/forward and 200-step overfit passed. Resume probe selected an upstream empty placeholder parameter; change probe to a nonempty trained tensor, preserve the completed-check evidence/checkpoint and continue the remaining checks.
