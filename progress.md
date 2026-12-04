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
