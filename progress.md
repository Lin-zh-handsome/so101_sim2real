# Progress

## 2026-12-04 — P1 initialization
- Connected to the requested two-3090 server with existing SSH access.
- Confirmed p1 is empty and created an isolated project plus these planning files.
- No existing robotics project, environment, process or dataset was modified.

- Implemented scene extension, six named joint/actuator mappings, synchronized RGB/state observations, Gymnasium interface, sparse reward, diagnostics and measured-calibration placeholder.
- Wrote the acceptance suite: actuator response, gripper contact, cameras, seeds, >=50 physical reachability probes, sparse-reward cases, Gymnasium checker and 60 simulated seconds of continuous operation. Tests have not yet run.
- Restarted only this project's slow download processes through a task-only SSH proxy; installation and upstream fetch remain server-side.

- User clarified that the local computer uses a mobile hotspot: stop the task-only reverse proxy immediately; all model/dependency downloads must use the server network. Only small code/commands/status may traverse SSH.

- Model, 26 upstream files and isolated dependencies installed directly on the server; package installed editable.
- Four real actuator-driven grasp-pose probes and 15 camera/home checks completed. Fixed the home pose using these measurements; retained the upstream wrist camera mount and calibration.
- Starting the full P1 acceptance suite, including 50 random physical reachability probes and 60 simulated seconds of continuous dual-camera stepping.

- Full actual acceptance finished: 21 passed in 4.92 s. 50 actuator-driven random grasp poses: mean 0.144 mm, max 0.187 mm endpoint position error. All six reward cases passed. Continuous 60 s / 12000 physics steps had zero MuJoCo warnings.
- Generated both 256x256 camera screenshots, a 200-frame / 20 fps / 10 s motion-and-gripper video, workspace plot, dependency lock and P1_REPORT.md. Video first/last frames were decoded successfully on the server. No media copied to the local computer.

- Published runnable source, pinned upstream assets, dependency instructions, configuration, tests and P1_REPORT.md directly from the server to https://github.com/Lin-zh-handsome/so101_sim2real (main). Source implementation commit: 44b77fc.
- P1 complete. All test and demo processes finished; no training or P2 process launched. Media and raw acceptance records remain server-side under artifacts/.

## 2026-12-04 — requested white appearance
- Changed 11 housing materials to white in the scene builder; retained both original black motor materials and the original vendored model.
- Actually rendered fresh top/wrist screenshots and a 200-frame, 20 fps, 10 s video on one GPU. Checked both material groups and decoded the updated video. Updated README, third-party notice and P1 report.
- Prepared the requested updated viewing copy (about 1 MB) in the app preview directory.

## 2026-12-04 — P2 authorized
- Restored current clean server checkout, preserving the white housing / black motors update after the reviewed P1 commit. Read environment, probe IK, planning files and configuration. Both GPUs idle at startup.
- Froze development/acceptance seed ranges and true grasp/lift/drop criteria before controller tuning.
- User explicitly reaffirmed server-only external network traffic; recorded this preference.

- Initial P2 development: 5/5 complete true pick-and-place episodes. Refined placement using the post-transfer object offset/tilt and added measured criteria to every state. Next run uses all 40 predeclared development seeds before the held-out 100-seed acceptance.

- Measured-stage development verification: all 40 predeclared development seeds (0–19 and 100–119) succeeded with bilateral airborne lift, no drop, no numerical failure and zero robot/table/self penetration. Mean task time about 6.95 s.
- Frozen final controller before the independent 31000–31099 evaluation. Added a 2 mm cube/table penetration exclusion alongside the existing 2 mm robot collision exclusion; no environment parameter or reward change.
- Starting independent 100-seed evaluation and the required P1 regression concurrently on one selected rendering GPU.

- Independent 100-seed evaluation finished 100/100 true success, mean 6.941 s (max 7.00 s); all nine stages 100/100, zero drops, numerical failures or robot penetration. P1 21/21 passed.
- Applied the user's black-cube request. Starting final black-appearance acceptance/P1 regression and representative videos; the controller is unchanged. All execution stays on the server.

- Final black-cube acceptance completed: 100/100 true pick-and-place successes, mean 6.941 s, max 7.00 s, all 9 stage checks 100/100. No drops, numerical failures or robot/table/self penetration. Maximum cube/table soft-contact penetration 1.797 mm, below the predeclared 2 mm rejection limit. Minimum per-episode peak cube-bottom lift 42.483 mm.
- Final P1 regression: 21 passed, 4 standard Gymnasium warnings, 5.22 s.
- Recorded 3 full black-cube success videos (seeds 31000,31049,31099) with top/wrist/side views. No natural failure occurred; separately recorded controlled empty-grasp diagnostic seed 0, correctly rejected at close, excluded from acceptance.
- Copied only lightweight numerical records to results/p2/ for GitHub publication; all videos remain in artifacts/p2/videos_black/ on the server. Refreshed the earlier P1 motion video to show the current black cube.

- Provided the requested complete pre-rotation expert video, seed 31000, top/wrist/side views. Added configurable top-camera quaternion with +90-degree world-z roll, intended to rotate the rendered top image clockwise. Starting direct image-direction verification, final-config held-out replay, P1 regression and updated full videos.

- Completed actual clockwise camera validation, final-config held-out 100-seed replay (100/100, 6.941 s mean), P1 regression (21 passed, 4.94 s), and 3 updated full success videos plus the excluded empty-grasp diagnostic.
- Prepared P2_REPORT.md, README instructions and final lightweight numerical results under results/p2/. Final controller has not been tuned on held-out seeds; user-requested cube/camera appearance changes were separately replayed.

- Published P2 source, final black-cube / clockwise-top-camera configuration, P2_REPORT.md and ~0.5 MB numerical records directly from the server to main (implementation commit 1ba7c5c).
- Provided the explicitly requested pre/post-rotation full seed-31000 viewing copies (about 0.85 MB each) and a small camera comparison image. All other videos and raw runs remain on the server.
- P2 complete and stopped pending project-lead review. No P3 dataset collection or policy training started.

## 2026-12-04 — P3 authorized
- Restored clean P2 checkout and current final black-cube / clockwise-top-camera configuration. Existing expert callback is post-step; use an environment recording wrapper instead, preserving expert control logic.
- Predeclared pilot/train/validation/future-test seed pools and formal replay-selection RNG. No overlap with P2 acceptance.
- h5py is not present in this project venv; installing it directly with server networking.

- Pilot accepted after actual full integrity checks and 10 stored-action replays: 10/10 true task success; physical state/time/signal errors zero. Recorded the 1-LSB rendering variation rather than treating it as a state-alignment defect. Formal replay image tolerance predeclared; no expert change.
- Prepared distribution/coverage plots, training-only normalization statistics and sample screenshots. Commit the implementation before formal collection so the dataset manifest records the exact code version.

- Formal_v1 native process failure: SIGSEGV; 112 completed attempts logged before termination. Partial HDF5 and attempt logs preserved; native_interruption.json records available evidence. Switch execution to short isolated shards and log attempt starts before execution.

- Recovery plan: retain the 112 completed HDF5 episodes with their original collection commit, append 88 missing episodes from short isolated workers, then validate and replay the complete merged file. Start/end attempt events are now written before each execution.

- Formal data, full validation, 10 replay tests and requested distribution/coverage/sample figures all completed. Dataset exact size after manifest finalization: 515263636 bytes.
- Expert control code and P2 scene/control/success criteria remain unchanged. Future test seeds 53000–53099 have not been executed. All data and artifacts remain server-side.

- Prepared P3_REPORT.md, manifest, per-episode and attempt CSVs, pilot/formal validation, replay results, distribution/coverage figures and 3 sample contact sheets under results/p3/ (~0.95 MB). Large HDF5 stays server-side; no P3 experiment data copied locally.
- Ready to publish the data interface and validated dataset documentation. P4 policy training has not started.

- Published P3 code, report, manifest, all-attempt/episode tables, validation/replay results, statistics, figures and sample screenshots directly from server to main (delivery commit 97411f0).
- P3 complete and stopped pending acceptance. Formal HDF5 remains only on server at datasets/p3/formal_v2/demonstrations.hdf5 (515,263,636 bytes); no policy training or DSRL work started.

## 2026-12-04 — requested top-camera glare adjustment
- Current headlight ambient/diffuse (0.45/0.6) plus main-light diffuse 0.8 can overexpose the gray table and white housing. Added an optional fixed soft-light/matte profile in configs/p1_matte_preview.yaml; default P3 configuration and its recorded image data remain as originally collected.
- Render a before/after comparison on saved positive-coordinate trajectory seed 51003; check the physical replay and image brightness.

- Completed requested top-camera glare comparison with actual rendering of both profiles. Published the comparison and optional matte-light YAML; no P3 data rewritten and no training started.

- User clarified that a natural amount of reflection should remain. Prior preview explicitly zeroed specular highlights; new independent soft-gloss profile retains moderate table/plastic/motor highlights while keeping the lower total illumination. Rendering a matched-state comparison; P3 data/default remain unchanged.

- Completed and rendered the user-refined soft-gloss profile, compared against the prior full-matte preview, and prepared the new comparison for review. No formal data regeneration or training.

## 2026-12-04 — selected soft-gloss P3 recollection authorized
- Continuing the existing file-based plan. Preserve prior datasets/results, promote the accepted lighting profile to an explicit collection config, then recollect and validate 180/20 episodes on the server. GitHub synchronization is authorized after completion.

- Added configs/p3_soft_gloss.yaml with exactly the accepted preview lighting; collection --config now propagates to all workers and the saved config is loadable for replay. Expert, physical parameters, seed pools and camera poses unchanged. Starting 10 separate pilot episodes before the fresh formal collection.

- The selected-lighting pilot passed full integrity and all 10 stored-action replays. Starting a fresh formal_soft_gloss_v1 run from all 200 primary formal seeds, without copying old image data; two <=20-episode workers share GPU 1.

- Completed fresh soft-gloss formal collection and all required data checks: 180 train +20 validation, 200/200 strict successes, zero collection failures/interruption. All 55,926 images read successfully; 27,763 pre-step and actual-control checks passed.
- Completed 10 fixed-random stored-action replays: all succeeded, all recorded physical states/time/reward/signals/images match. Rebuilt distribution figures, samples and training-only normalization statistics.
- Finalized P3_REPORT.md and README for current formal_soft_gloss_v1 data, archived the original-lighting report beside its numerical records, and prepared results/p3_soft_gloss for direct server-to-GitHub publication. Old data retained; no P4 training or DSRL started.

- P3 selected-lighting recollection, full checks, replay validation and all lightweight deliverables are complete. This delivery publishes the new canonical dataset report, manifests, numeric records and sample figures; the 454 MB HDF5 stays on the server. Stop here pending P4 review.

## 2026-12-04 — requested two current-dataset presentation samples
- User requested two samples in the previous video format for a presentation. Prepare saved-action replay videos for seeds 51000 and 51003 with top/wrist/side views; transfer only these explicitly requested compact files.

- Prepared and fully decoded the two requested current-dataset videos, top/wrist/side at 20 fps with Chinese presentation captions. Server originals and replay metadata: artifacts/p3/soft_gloss_presentation/.
- Delivered only the explicitly requested two compact videos to the local outputs/so101_p3_soft_gloss_samples/ folder (782,954 and 716,241 bytes; total 1,499,195 bytes). HDF5, remaining media and experiment files stay on server.

## 2026-12-04 — P4 authorized
- Restored server plan. P4 permits baseline training/evaluation, without innovation modules. Preparing official implementation and an isolated dependency environment; dataset choice is pending.

- Dataset choice resolved: formal_soft_gloss_v1. Official baseline source now server-side. Keep the established Python3.13 project environment so MuJoCo and physical evaluation versions remain identical to P3; add training-only dependencies within this project environment.

- Actual batch64 forward/backward passed (4,136,371,712 peak allocated bytes); 200-step minibatch overfit improved fixed loss 1.57350 ->0.156465. A resume-test reduction on the official empty placeholder tensor failed; corrected probe selection and continue from its saved checkpoint without repeating passed checks.

- Resume continuation needed the selected raw minibatch reconstructed outside the skipped optimization block; moved that construction before both paths. Completed data/overfit results are retained.

- All required P4 preflight checks passed. Batch64 fits on one3090; eight-environment batched evaluation uses about0.52GB allocated model memory, allowing training/evaluation concurrency on the same card.
- Formal run configured for latest soft-gloss data, seed0,250 epochs, EMA evaluations at50/100/150/200/250 on53000-53049. Last-state checkpoint every5 epochs and all five evaluation checkpoints retained. Source and preflight are ready to publish before launching training.

- Formal pipeline started independently on the server (PID42621; training PID42623), GPU1 only. Confirmed first effective batch: loss1.157808, peak allocated4,560,985,088 bytes. Routine resource sampling is hourly.
- Added final result exporter for loss/strict-success curves, all250 evaluation rows, best-checkpoint selection, matched-state representative videos, final P4_REPORT and direct server GitHub publication. This reporting step will run automatically after training and all required evaluations finish.

- Reviewed the supplied DSRL paper for the user's low-data/task-difficulty discussion. Recorded paper-specific10-demo evidence, deterministic-sampling requirements and steering limitations in findings.md. Existing180-demo baseline is retained; no additional training or RL jobs were started.

- P4 training/evaluation finished; all five checkpoints retained. Prepared losses, closed-loop curves, complete per-episode records, representative saved-action videos and P4_REPORT. Best epoch250: 49/50 strict successes. Large artifacts remain server-side; this final delivery publishes only lightweight evidence.
