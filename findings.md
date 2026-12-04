# Findings

- Server: hanjinwei@192.168.188.2; two RTX 3090 GPUs; both idle at initial check.
- Existing /home/hanjinwei/p1 was empty; this independent project uses its own virtual environment.
- Official Menagerie robotstudio_so101 model already defines timestep 0.005, position actuators, primitive arm collisions, gripper contact geometry and camera mount. Preserve these upstream settings.
- Upstream README declares Apache-2.0 and MuJoCo >=3.1.3. Exact source revision will be recorded after fetch.
- Reference projects: https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101 ; https://github.com/aviadarn/so101-lerobot ; https://huggingface.co/docs/lerobot/en/so101 . The reference implementation uses different frequency/units; P1 retains the user's frozen 20 Hz and radians.

- Official SO101 source revision resolved via GitHub connector: 3abca2e302625cec9429c49806121ea2855cef81 (2026-09-28 wrist_roll range correction), Apache-2.0. Download uses a pinned directory manifest, no whole-repository tree.
- Mobile-hotspot constraint: no downloads through the local computer; the reverse proxy was stopped. Model and dependency transfers use server-origin networking.

- Actual model: MuJoCo 3.17.0; 13 position coordinates, 12 velocity coordinates, 6 actuators. Four representative physical grasp-pose probes had about 0.10–0.16 mm position error and no robot penetration >1 mm at the endpoint.
- The initial draft home pose pointed the wrist camera away from the table. Three fixed downward-facing candidate homes were physically checked across five seeds. Selected radians [0,-0.6,0.6,1.2,0,1], measured grasp site approximately [0.23247,-0.00098,0.08633] m; no penetration >1 mm and red cube pixels present in wrist views. Some overhead views have natural arm occlusion.

- User requested white robot housing with motors kept black. The upstream model defines 11 yellow housing materials and two black STS3215 motor materials. Override the housing material colors in the project scene builder; preserve the vendored upstream XML.

## P2 development findings
- First 5 full env.step-only episodes (seeds 0–4) completed all stages in 6.95–7.00 s with verified bilateral lift, no drop and no robot/table/self penetration.
- The asymmetric jaw shifts the cube about 8 mm on closure. The expert compensates using the measured held-object-to-gripper transform. Transport also caused small contact slip/tilt; refresh this measured transform after transfer and use actual cube vertical extent when placing.
- Added explicit measured stage criteria (pose errors, bilateral forces, airborne hold, target alignment, release and withdrawal), not merely completed-command flags. Monitor samples every 0.005 s via a read-only subclass hook; base P1 physics and reward stay as supplied.

- First held-out acceptance (31000–31099, original red cube) achieved 100/100 true success, mean 6.941 s, no drops/numerical failure/robot collision. P1 regression passed 21/21.
- User then requested a black cube. Only cube visual RGBA changes to [0.04,0.04,0.04,1]; controller, physics, random region, yaw distribution, reward and metrics remain frozen. Re-run the same held-out protocol for the final black appearance, without tuning the controller on those seeds.
- All development and first held-out episodes succeeded, so no natural failure is available. Deliver a clearly labeled controlled empty-grasp diagnostic video: the controller intentionally closes too high above the cube, through env.step; it must be rejected at the bilateral-contact stage and is excluded from acceptance statistics.

- User requested the completed full video first, then a 90-degree clockwise top-view rotation to match the real camera. Provided only the requested ~0.85 MB success video for preview. Implement the roll as camera extrinsics (top_quat), not an image postprocess; validate actual rendering against clockwise/counterclockwise pixel rotation.

- Actual top-camera direction check: new image matches the prior image rotated clockwise 90 degrees with mean absolute difference 0.027974/255; counterclockwise mismatch 30.616760/255. Wrist image, robot state and cube pose unchanged in the matched-seed comparison.
- Final camera-updated acceptance also achieved 100/100 genuine successes, mean 6.941 s, zero drops/numerical failures/robot collisions; P1 21/21 passed. All final top/wrist/side videos generated and decoded on server.

## P3 verified pilot findings
- Environment wrapper captures o_t before env.step and reads actual actuator data.ctrl afterward; expert.py and control behavior unchanged. Pilot 10 strict successes: 1381 actions / 1391 observations, HDF5 25,823,147 bytes; all dimensions, timestamps, ranges, terminal flags and 2782 RGB images checked.
- Replayed all 10 stored action sequences: 10 task successes; robot states, cube poses, timestamps, reward/done flags exactly equal. GPU rendering can differ at the least-significant color bit, including on one device. Pixel differences are retained; a max 1/255 and mean 1e-5/255 image-comparison tolerance is specified before formal collection. State matching tolerances stay 1e-6 rad / 1e-6 pose / 1e-9 s, with observed errors zero.

- First formal native process died with SIGSEGV after 112 logged strict successes. The partial HDF5 opens read-only and contains 112 flushed complete episode groups. Disk free ~727 GB and RAM available ~44 GB at diagnosis; kernel logs are not readable under this account. Root native cause is unconfirmed. Preserve the failed run and recover its completed groups; collect only remaining 68 train +20 validation successes using isolated <=20-episode workers, two workers on the same GPU.

- Recovery completed: reused 112 flushed complete successes and collected remaining 68 train +20 validation successes in five <=20-episode workers, two workers on GPU 1. Final 180/20 HDF5 passed all-data checks: 27,763 actions, 27,963 observations, 55,926 RGB images, no missing/constant image or alignment error.
- Formal replay sample fixed by RNG 54000 (9 train +1 validation): 10/10 true success, all robot/cube/time/signal errors zero. One trajectory had max pixel difference 1/255, mean 3.633e-7/255; image comparison passed its predeclared tolerance.
- Initial XY samples occupy all 16 cells of the 4x4 grid, with x 0.180069–0.249992 m, y -0.069860–0.014997 m, yaw -179.680–178.590 deg. Mean length 138.815 steps (min136,max140).
- Actual gripper command example is -0.1745299995 rad while next measured gripper position is 0.0904987454 rad, demonstrating labels are commands rather than next-state measurements.
- Merged dataset preserves per-episode collection versions (c7853ea and 6a01643), source-file/episode provenance and the native interruption record. Corrected global attempt-to-episode references in the final manifest; observation/action arrays unchanged.

- Glare preview on saved seed 51003: original initial top image near-white fraction 51.2953%, matte-light preview 0%, mean RGB changes from [233.41,237.85,240.51] to [125.70,130.97,136.03]. Both matched-action replays strictly successful with zero robot/cube/time error and identical reward/done signals.
- Optional lighting profile only; default P3 YAML and 200-episode HDF5 are unchanged. A decision to adopt the preview lighting entails synchronized re-rendering of training/validation image observations before training.

- User clarified the goal is moderate natural reflection, not a fully matte surface. New optional p1_soft_gloss_preview.yaml restores nonzero material/light specularity at reduced overall illumination. Matched seed-51003 replay still strictly successful with zero physical-state/time deviation; top initial maximum 248/255 and mean RGB ~[142.16,147.05,151.96], with visible gentle highlights. Default P3 configuration/data unchanged.

- User selected the right-side balanced soft-gloss preview and authorized a fresh 200-episode P3 collection. Both GPUs currently idle; use GPU 1 only with two short-lived collection workers. Default config merging needs to accept the lighting section stored in the new manifest for saved-action replay.

- Selected-lighting pilot: 10/10 strict successes, 1381 actions/1391 observations; all 2782 images and all pre-step/control-label checks passed. All 10 saved-action replays succeeded with identical robot/cube states and timestamps.

- Fresh selected-lighting formal run: 200/200 strict successes in 10 short workers, two concurrently on GPU 1; zero failed attempts or native interruptions. 27,763 actions, 27,963 observations, 55,926 images; full integrity passed. Dataset 454,021,748 bytes.
- Formal fixed-random replay sample: 10/10 true success and consistency; max robot/cube/time/image error zero. Mean trajectory length 138.815 steps (6.94075 s), 4x4 initial-position coverage 16/16. Prior formal_v2 HDF5 remains intact.

- Requested presentation samples recorded from current formal_soft_gloss_v1 saved actions: seed 51000 (X20.905/Y-6.598 cm, yaw104.593 deg, 7.00 s) and seed 51003 (X21.158/Y+1.017 cm, yaw130.502 deg, 6.95 s). Both strict-success replays have zero robot/cube/time/image error.
- Three-view 768x352, 20 fps videos include initial coordinates/yaw, stage, measured lift/drop and final success captions. Entire videos decoded successfully (161/160 frames); server viewing check confirmed clear Chinese text and current balanced lighting.

- P4 prompt references old e379302/formal_v2, while current published delivery is 4e1d57e/formal_soft_gloss_v1. Seed splits and action counts match, but image appearance differs.

- User confirmed latest soft-gloss data for P4. Official Stanford source 5ba07ac6661db573af695b419a7947ecb704690f (MIT) retrieved directly by server; selected policy/network/EMA/normalizer modules copied unchanged into vendor/stanford_diffusion_policy. Use official constructor widths [256,512,1024] and timestep embedding256, both supported upstream defaults, with two independent ResNet18 encoders.

- P4 preflight completed: 200 episode-boundary cases, 23,728 train and 2,635 validation windows, exact one-time /255 image conversion, batch64 forward/backward peak4,136,371,712 bytes. Official baseline has117,102,298 parameters. Small-batch fixed loss1.57350 ->0.156465 after200 updates. Resume next-loss difference0 and max trained-parameter difference3.73e-9.
- Phase-independent monitor passed two saved physical expert replays and rejected a controlled goal-without-grasp episode despite environment success. Eight debug environments (60010-60017) ran16 real control steps each through the same batched evaluator; no formal evaluation seeds used.

## DSRL paper discussion — 2026-12-04 (design only)

- Read the user-provided local PDF, "Steering Your Diffusion Policy with Latent Space Reinforcement Learning", arXiv:2506.15799v2. No PDF upload/download or new experiment was needed.
- Section5.4, Table2, printed page8: the single-task Franka cube-to-bowl example trains the base policy on10 human demonstrations; evaluation is2/10 before steering and9/10 afterward, after3500 online steps (about40 episodes). This is a particular setup, not a universal requirement to use10 demos.
- Sections3–4, pages4–5: freeze the base diffusion policy and optimize its initial-noise distribution through a separate RL actor. DDIM provides a deterministic mapping for fixed observation/noise. Current P4 evaluation uses100-step stochastic DDPM, so a DSRL-compatible deterministic-sampling baseline must be evaluated separately before interpreting remaining improvement room.
- AppendixC.1, pages20–21: online experiments use DDIM; inference steps vary by task (e.g.8 for Robomimic Lift/Can/Square,100 for Transport,5 for Gym). Do not claim one universal inference-step count.
- Limitations, page18: highly concentrated behavior from narrow data can reduce available steering choices. Reducing demonstrations does not itself guarantee a useful DSRL base policy.
- User hypothesizes that the current task is easy and/or180 expert episodes are abundant. Latest known200-epoch score48/50 (96%) leaves4 observed percentage points on that particular evaluation set. This does not establish which cause dominates.
- Discussion proposal: retain the180-demo reference; first assess the same frozen model with deterministic sampling and latent-noise sensitivity, then compare predeclared10/50/180 subsets under consistent training/selection rules on the same task. If low-data bases also saturate, design task-difficulty variants separately. No few-demo retraining, task change, or P5 RL launch has been authorized by this discussion.

- P4 completed250 epochs and all250 fixed-seed evaluation episodes. Best epoch250 strict success49/50; grasp100.0%, lift100.0%. Peak training allocation4.67GiB on one3090.
