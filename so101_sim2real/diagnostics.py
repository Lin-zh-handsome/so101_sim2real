"""P1 pose/reachability probes; this is not a task expert or data collector."""
import numpy as np
import mujoco
from scipy.optimize import least_squares
from .config import JOINT_NAMES

def solve_probe_pose(env, xyz, seed=None):
    """Find a downward-facing open grasp pose using the actual MJCF kinematics."""
    probe = mujoco.MjData(env.model)
    site = env.model.site("gripperframe").id
    target = np.asarray(xyz,dtype=float)
    low,high = env.action_space.low[:5].astype(float),env.action_space.high[:5].astype(float)
    def residual(q):
        probe.qpos[env.qpos_indices[:5]] = q
        probe.qpos[env.qpos_indices[5]] = env.cfg["robot"]["gripper_open"]
        mujoco.mj_forward(env.model,probe)
        rotation=probe.site_xmat[site].reshape(3,3)
        return np.r_[probe.site_xpos[site]-target,0.10*(rotation[:,0]-[0,0,-1]),0.001*q[4]]
    starts = [np.asarray(seed if seed is not None else env.cfg["robot"]["home"],dtype=float)[:5],
              np.array([0,-0.8,1.0,1.0,0]),np.array([0,0.8,-1.0,-1.0,0]),
              np.array([0,-1.0,0.0,1.0,0])]
    best=None
    for start in starts:
        fit=least_squares(residual,np.clip(start,low+1e-5,high-1e-5),bounds=(low+1e-6,high-1e-6),
                          max_nfev=200,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        residual(fit.x)
        error=np.linalg.norm(probe.site_xpos[site]-target)
        axis_error=np.linalg.norm(probe.site_xmat[site].reshape(3,3)[:,0]-[0,0,-1])
        candidate={"action":np.r_[fit.x,env.cfg["robot"]["gripper_open"]],
                   "position_error":float(error),"axis_error":float(axis_error)}
        if best is None or error+0.1*axis_error < best["position_error"]+0.1*best["axis_error"]:
            best=candidate
        if error<0.001 and axis_error<0.02:
            break
    return best

def drive_probe(env, target_action, seconds=1.0, observe=False):
    """Move position actuators smoothly for a physical acceptance probe."""
    start=env.data.qpos[env.qpos_indices].copy()
    steps=max(1,round(seconds/env.control_dt))
    trajectory=[]
    for k in range(1,steps+1):
        t=k/steps
        blend=3*t*t-2*t*t*t
        action=start+(np.asarray(target_action)-start)*blend
        if observe:
            obs,_,term,trunc,info=env.step(action)
            trajectory.append((obs,info))
            if term or trunc: break
        else:
            env.data.ctrl[env.actuator_ids]=action
            mujoco.mj_step(env.model,env.data,nstep=env.frame_skip)
    return trajectory

def robot_penetration(env):
    result=[]
    for i in range(env.data.ncon):
        c=env.data.contact[i]
        if c.dist < -0.001 and (c.geom1 in env.robot_geom_ids or c.geom2 in env.robot_geom_ids):
            result.append({"geom1":env.model.geom(c.geom1).name,"geom2":env.model.geom(c.geom2).name,
                           "depth":float(-c.dist)})
    return result
