"""Inspect real joint response and solve representative task poses."""
import os
from _rendering import configure_rendering
configure_rendering()
from pathlib import Path
import numpy as np
import mujoco
from so101_sim2real import SO101PickPlaceEnv
from so101_sim2real.diagnostics import solve_probe_pose,drive_probe,robot_penetration
from PIL import Image

root=Path(__file__).resolve().parents[1]
out=root/"artifacts"/"development"
out.mkdir(parents=True,exist_ok=True)
env=SO101PickPlaceEnv()
obs,info=env.reset(seed=0)
print("MODEL",mujoco.__version__,env.model.nq,env.model.nv,env.model.nu,flush=True)
print("HOME",obs["robot_state"],"SITE",env.data.site("gripperframe").xpos,
      "AXES",env.data.site("gripperframe").xmat.reshape(3,3),flush=True)
print("COLLISIONS",robot_penetration(env),flush=True)
for key in ["top_rgb","wrist_rgb"]:
    Image.fromarray(obs[key]).save(out/f"{key}.png")
print("BOUNDS",env.action_space,flush=True)
for xyz in [[.18,-.05,.018],[.22,0,.018],[.20,.09,.018],[.25,-.07,.018]]:
    sol=solve_probe_pose(env,xyz)
    print("IK",xyz,{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in sol.items()},flush=True)
    env.reset(seed=0)
    drive_probe(env,sol["action"],seconds=1.5)
    drive_probe(env,sol["action"],seconds=.5)
    print("PHYSICAL",env.data.site("gripperframe").xpos,"COLLISIONS",robot_penetration(env),flush=True)
env.close()
