# Third-party notices

## MuJoCo Menagerie SO101 model
- Repository: https://github.com/google-deepmind/mujoco_menagerie
- Directory: robotstudio_so101
- Revision: 3abca2e302625cec9429c49806121ea2855cef81
- License: Apache License 2.0; original notice retained in vendor/robotstudio_so101/LICENSE.
- This project preserves the model, mesh assets, actuator parameters and gripper contact settings. The scene builder adds a table, free cube, green visual target and overhead camera, adjusts offscreen rendering size, retains the upstream wrist camera, and applies the requested fixed white housing appearance while retaining the original black motor materials.
- The upstream README credits The Robot Studio / I2 RT Robotics and links the original SO-ARM100/SO101 model source. Original README and changelog are retained.

## Reference only
- https://github.com/aviadarn/so101-lerobot — reviewed for task/interface context; no source code copied.
- https://huggingface.co/docs/lerobot/en/so101 — robot/hardware interface reference; no source code copied.
- MuJoCo and Gymnasium are installed as external dependencies under their respective licenses.

## Stanford Diffusion Policy

Official policy, vision, U-Net, normalization and EMA modules are copied unchanged from https://github.com/real-stanford/diffusion_policy at commit5ba07ac6661db573af695b419a7947ecb704690f. MIT license and source manifest are in vendor/stanford_diffusion_policy/.
