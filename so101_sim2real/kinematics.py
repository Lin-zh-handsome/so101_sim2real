"""Pose IK (inverse kinematics) for the five-axis SO101 arm."""
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .diagnostics import solve_probe_pose

class IKError(RuntimeError):
    pass

def grasp_rotation(yaw):
    approach=np.array([0.,0.,-1.])
    closing=np.array([np.cos(yaw),np.sin(yaw),0.])
    return np.column_stack([approach,np.cross(closing,approach),closing])

class GraspIK:
    def __init__(self,env):
        self.env=env
        self.data=mujoco.MjData(env.model)
        self.site=env.model.site("gripperframe").id
        self.low=env.action_space.low[:5].astype(float)+1e-6
        self.high=env.action_space.high[:5].astype(float)-1e-6

    def solve(self,xyz,yaw,seed=None):
        target=np.asarray(xyz,dtype=float)
        rotation=grasp_rotation(yaw)
        base=(solve_probe_pose(self.env,target)["action"] if seed is None else np.asarray(seed)).copy()
        def residual(q):
            self.data.qpos[self.env.qpos_indices[:5]]=q
            mujoco.mj_forward(self.env.model,self.data)
            current=self.data.site_xmat[self.site].reshape(3,3)
            return np.r_[self.data.site_xpos[self.site]-target,
                         .08*Rotation.from_matrix(rotation@current.T).as_rotvec()]
        residual(base[:5])
        current=self.data.site_xmat[self.site].reshape(3,3)
        current_yaw=np.arctan2(current[1,2],current[0,2])
        desired_roll=base[4]+np.arctan2(np.sin(yaw-current_yaw),np.cos(yaw-current_yaw))
        starts=[]
        for delta in [0.,-2*np.pi,2*np.pi]:
            start=base[:5].copy();start[4]=desired_roll+delta
            if self.low[4]<=start[4]<=self.high[4]:
                starts.append(start)
        starts.append(base[:5])
        best=None
        for start in starts:
            fit=least_squares(residual,np.clip(start,self.low,self.high),
                              bounds=(self.low,self.high),max_nfev=160,
                              ftol=1e-9,xtol=1e-9,gtol=1e-9)
            error=residual(fit.x)
            pe=float(np.linalg.norm(error[:3]))
            oe=float(np.linalg.norm(error[3:])/.08)
            candidate={"action":np.r_[fit.x,self.env.cfg["robot"]["gripper_open"]],
                       "position_error":pe,"orientation_error":oe}
            if best is None or pe+.08*oe<best["position_error"]+.08*best["orientation_error"]:
                best=candidate
            if pe<.0005 and oe<.01: break
        if best["position_error"]>.001 or best["orientation_error"]>.03:
            raise IKError(f"Unreachable pose xyz={target.tolist()} yaw={yaw:.4f}: "
                          f"position={best['position_error']:.5f}m rotation={best['orientation_error']:.4f}rad")
        return best

    def check_joint_path(self,start,goal,steps):
        """Inspect every command and its midpoint using scratch robot coordinates only."""
        self.data.qpos[:]=self.env.data.qpos
        maximum=0.
        for t in np.linspace(0,1,steps*2+1):
            blend=3*t*t-2*t*t*t
            q=start+(goal-start)*blend
            self.data.qpos[self.env.qpos_indices]=q
            mujoco.mj_forward(self.env.model,self.data)
            for i in range(self.data.ncon):
                c=self.data.contact[i]
                if self.env.cube_geom_id in (c.geom1,c.geom2): continue
                if c.geom1 in self.env.robot_geom_ids or c.geom2 in self.env.robot_geom_ids:
                    maximum=max(maximum,float(-c.dist))
        if maximum>.002:
            raise IKError(f"Planned path robot/table/self penetration {maximum:.6f}m")
        return maximum
