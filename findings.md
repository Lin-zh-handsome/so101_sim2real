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
