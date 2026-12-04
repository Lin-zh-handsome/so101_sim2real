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
