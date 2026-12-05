# Findings

User authorized USB-A insertion environment and expert implementation, one fixed demonstration plus 20 random tests. Existing SO101 code is under /home/hanjinwei/p1/so101_sim2real. Pi0.5 is paused. Upstream geometry and feasibility have not yet been verified on this arm.

Git HTTPS clone failed for both upstream repositories with GnuTLS -110. Downloading source archives directly on server via codeload.github.com succeeds for mjfit; no training dependencies changed.

Verified mjfit v0.1.0 at 5833f465896e1e06bc4be4f003be847f5183a4db (MIT):12x4.5mm opening,8x1.5mm tongue offset1mm,100um per-side clearance,12mm plug with5.1mm pocket and5mm plate. Original static asset retained; task asset changes only handle outline to25x25mm and total mass20g. Earcut2.1.0 installed into isolated generator_dependencies using Tsinghua, no project environment mutation.

Actual preview: stable bilateral friction grasp after350ms,39.3N per jaw,0 MuJoCo warnings. Plug tip orientation about0.109deg roll,0.009deg pitch,0.057deg yaw error relative to socket; physical initialization uses no weld/mocap/attachment. Raw insertion geometry still100um per-side clearance.

Reversed and outside cases are physically blocked with7.330N/6.013N peak socket contact; partial2mm insertion remains reward0. A headless registered-environment check initially lacked MUJOCO_GL in its parent process; corrected by selecting EGL before importing MuJoCo.
