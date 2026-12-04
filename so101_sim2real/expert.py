"""Finite-state expert; every executed control command goes through env.step."""
from dataclasses import dataclass,asdict
import itertools
import numpy as np
import mujoco
from .env import SO101PickPlaceEnv
from .kinematics import GraspIK,IKError,grasp_rotation

STAGES=("pregrasp","descend","close","lift","transfer","place","release","retreat","settle")

@dataclass
class ExpertConfig:
    grasp_above_table: float=.0175
    approach_rise: float=.040
    lift_rise: float=.045
    lift_clearance: float=.020
    lift_hold_seconds: float=.20
    contact_force_N: float=.02
    drop_grace_seconds: float=.15
    severe_penetration_m: float=.002
    retreat_rise: float=.040
    arm_step_limit: float=.08
    place_clearance: float=.001

class PhysicsMonitor:
    def __init__(self,env,config):
        self.env=env;self.cfg=config;self.phase="reset"
        self.fixed_body=env.model.body("gripper").id
        self.moving_body=env.model.body("moving_jaw_so101_v1").id
        h=env.cfg["scene"]["cube_size"]/2
        self.corners=np.array(list(itertools.product([-h,h],repeat=3)))
        self.grasp_verified=False;self.dropped=False;self.numeric_failure=False
        self.lift_streak=0.;self.lost_streak=0.
        self.max_clearance=0.;self.max_penetration=0.;self.first_lift_time=None
        self.bilateral=False;self.table_contact=False;self.clearance=0.
        self.max_joint_jump=0.;self.max_arm_joint_jump=0.;self.max_gripper_jump=0.;self.max_planned_penetration=0.
        self.max_cube_table_penetration=0.
        self.samples=0;self.force_fixed=0.;self.force_moving=0.

    def observe(self,metrics):
        env=self.env;data=env.data
        self.samples+=1
        self.numeric_failure|=not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                                  and np.isfinite(data.qacc).all()) or bool(np.any(data.warning.number))
        rot=data.xmat[env.cube_body_id].reshape(3,3)
        bottom=(self.corners@rot.T+data.xpos[env.cube_body_id])[:,2].min()
        self.clearance=float(bottom-env.cfg["scene"]["table_top"])
        self.max_clearance=max(self.max_clearance,self.clearance)
        self.max_cube_table_penetration=max(self.max_cube_table_penetration,-self.clearance)
        ff=fm=0.;table=False
        for i in range(data.ncon):
            c=data.contact[i]
            if c.dist>0: continue
            if env.cube_geom_id in (c.geom1,c.geom2):
                other=int(c.geom2 if c.geom1==env.cube_geom_id else c.geom1)
                table|=other==env.table_geom_id
                body=env.model.geom_bodyid[other]
                if body in (self.fixed_body,self.moving_body):
                    force=np.zeros(6);mujoco.mj_contactForce(env.model,data,i,force)
                    if body==self.fixed_body: ff+=max(0.,force[0])
                    else: fm+=max(0.,force[0])
            elif c.geom1 in env.robot_geom_ids or c.geom2 in env.robot_geom_ids:
                self.max_penetration=max(self.max_penetration,float(-c.dist))
        self.force_fixed=ff;self.force_moving=fm
        self.bilateral=ff>=self.cfg.contact_force_N and fm>=self.cfg.contact_force_N
        self.table_contact=bool(table)
        dt=env.model.opt.timestep
        lifted=self.bilateral and not table and self.clearance>=self.cfg.lift_clearance
        self.lift_streak=self.lift_streak+dt if lifted else 0.
        if self.lift_streak+1e-9>=self.cfg.lift_hold_seconds:
            self.grasp_verified=True
            if self.first_lift_time is None:self.first_lift_time=float(data.time)
        if self.grasp_verified and self.phase in ("lift","transfer","place"):
            intended_touchdown=(self.phase=="place" and metrics["in_target"] and table)
            lost=not self.bilateral and not intended_touchdown
            self.lost_streak=self.lost_streak+dt if lost else 0.
            if self.lost_streak>self.cfg.drop_grace_seconds:
                self.dropped=True

    def summary(self):
        return {"grasp_lift_verified":bool(self.grasp_verified),"dropped":bool(self.dropped),
                "numeric_failure":bool(self.numeric_failure),
                "max_cube_bottom_clearance_m":self.max_clearance,
                "first_verified_lift_time_s":self.first_lift_time,
                "max_robot_penetration_m":self.max_penetration,
                "max_planned_penetration_m":self.max_planned_penetration,
                "max_action_joint_jump_rad":self.max_joint_jump,
                "max_arm_joint_jump_rad":self.max_arm_joint_jump,
                "max_gripper_jump_rad":self.max_gripper_jump,
                "max_cube_table_penetration_m":self.max_cube_table_penetration,
                "physics_samples":self.samples}

class MonitoredSO101Env(SO101PickPlaceEnv):
    """Read-only physical measurements at the existing 0.005s reward-evaluation hook."""
    monitor=None
    def _success_metrics(self):
        metrics=super()._success_metrics()
        if self.monitor is not None:self.monitor.observe(metrics)
        return metrics

class ScriptedExpert:
    def __init__(self,env,config=None,frame_callback=None,verbose=False):
        self.env=env;self.cfg=config or ExpertConfig()
        self.ik=GraspIK(env);self.frame_callback=frame_callback;self.verbose=verbose

    def run(self,seed):
        env=self.env
        env.monitor=None
        obs,info=env.reset(seed=seed)
        self.monitor=PhysicsMonitor(env,self.cfg);env.monitor=self.monitor
        self.steps=0;self.ended=False;self.env_success=False;self.failure=None
        self.stages={n:False for n in STAGES};self.stage_records=[]
        self.initial_pose=env.diagnostics()["cube_pose"].copy()
        self.grasp_yaw=None
        self.last_action=obs["robot_state"].astype(float).copy()
        self.last_obs=obs;self.last_info=info;self.phase="reset"
        try:
            yaw,grasp,pre=self.plan_grasp()
            self.grasp_yaw=yaw
            self.move(pre,1.0,"pregrasp");self.finish_stage("pregrasp",self.at_pose(self.pre_xyz,yaw))
            self.move(grasp,.7,"descend");self.finish_stage("descend",self.at_pose(self.grasp_xyz,yaw))
            closed=grasp.copy();closed[-1]=self.cfg_closed
            self.move(closed,.65,"close")
            self.hold(closed,.20,"close");self.finish_stage("close",self.monitor.bilateral)
            if not self.monitor.bilateral: raise RuntimeError("close: no bilateral physical finger forces")
            lift_xyz=env.data.site("gripperframe").xpos.copy();lift_xyz[2]+=self.cfg.lift_rise
            lift=self.ik.solve(lift_xyz,yaw,seed=closed)["action"];lift[-1]=self.cfg_closed
            self.move(lift,.9,"lift");self.hold(lift,.25,"lift")
            self.finish_stage("lift",self.monitor.grasp_verified and self.monitor.bilateral
                              and self.monitor.clearance>=self.cfg.lift_clearance)
            if not self.monitor.grasp_verified:raise RuntimeError("lift: did not sustain a bilateral airborne grasp")
            # Measure the actual held-object offset, including the asymmetric fixed jaw.
            site=env.data.site("gripperframe")
            local_offset=site.xmat.reshape(3,3).T@(env.data.xpos[env.cube_body_id]-site.xpos)
            self.held_offset=local_offset.copy()
            target=np.asarray(env.cfg["scene"]["target_xy"])
            cube_half=env.cfg["scene"]["cube_size"]/2
            floor=env.cfg["scene"]["table_top"]
            carry_cube=np.r_[target,floor+cube_half+self.cfg.lift_rise]
            carry_xyz=carry_cube-grasp_rotation(yaw)@local_offset
            carry=self.ik.solve(carry_xyz,yaw,seed=lift)["action"];carry[-1]=self.cfg_closed
            self.move(carry,1.1,"transfer");self.hold(carry,.15,"transfer")
            self.finish_stage("transfer",not self.monitor.dropped and self.monitor.bilateral
                              and self.monitor.clearance>=self.cfg.lift_clearance
                              and np.linalg.norm(env.data.xpos[env.cube_body_id,:2]-target)<.006)
            if self.monitor.dropped:raise RuntimeError("transfer: physical grasp lost")
            # Refresh offset after transport to account for real contact slip/tilt.
            site=env.data.site("gripperframe")
            local_offset=site.xmat.reshape(3,3).T@(env.data.xpos[env.cube_body_id]-site.xpos)
            vertical_half=cube_half*np.abs(env.data.xmat[env.cube_body_id].reshape(3,3)[2]).sum()
            place_cube=np.r_[target,floor+vertical_half+self.cfg.place_clearance]
            place_xyz=place_cube-grasp_rotation(yaw)@local_offset
            place=self.ik.solve(place_xyz,yaw,seed=carry)["action"];place[-1]=self.cfg_closed
            self.move(place,.8,"place");self.hold(place,.15,"place")
            self.finish_stage("place",self.last_info["in_target"] and -.001<=self.monitor.clearance<=.004
                              and self.at_pose(place_xyz,yaw))
            opened=place.copy();opened[-1]=env.cfg["robot"]["gripper_open"]
            self.move(opened,.35,"release")
            self.finish_stage("release",not self.monitor.bilateral and self.monitor.table_contact
                              and env.data.qpos[env.qpos_indices[-1]]>=env.cfg["robot"]["release_threshold"])
            retreat_xyz=place_xyz+[0,0,self.cfg.retreat_rise]
            retreat=self.ik.solve(retreat_xyz,yaw,seed=opened)["action"]
            self.move(retreat,.35,"retreat")
            withdrawn=float(env.data.site("gripperframe").xpos[2]-place_xyz[2])>=.030
            self.finish_stage("retreat",withdrawn and not self.last_info["robot_cube_contact"])
            if not self.ended:self.hold(retreat,1.0,"settle")
            self.finish_stage("settle",self.env_success)
        except (IKError,RuntimeError,ValueError) as exc:
            self.failure=str(exc)
        finally:
            env.monitor=None
        physics=self.monitor.summary()
        genuine=(self.env_success and all(self.stages.values()) and physics["grasp_lift_verified"]
                 and not physics["dropped"] and not physics["numeric_failure"]
                 and physics["max_robot_penetration_m"]<=self.cfg.severe_penetration_m
                 and physics["max_cube_table_penetration_m"]<=self.cfg.severe_penetration_m)
        return {"seed":int(seed),"success":bool(genuine),"environment_success":bool(self.env_success),
                "failure":self.failure if self.failure else (None if genuine else "strict physical/stage criterion failed"),
                "failure_stage":None if genuine else self.phase,
                "control_steps":self.steps,"completion_time_s":float(env.data.time),
                "initial_cube_pose":self.initial_pose.tolist(),"final_cube_pose":env.diagnostics()["cube_pose"].tolist(),
                "grasp_yaw_rad":getattr(self,"grasp_yaw",None),"stages":dict(self.stages),
                "stage_records":list(self.stage_records),**physics}

    @property
    def cfg_closed(self):return self.env.cfg["robot"]["gripper_closed"]

    def plan_grasp(self):
        pose=self.initial_pose
        rot=self.env.data.xmat[self.env.cube_body_id].reshape(3,3)
        cube_yaw=float(np.arctan2(rot[1,0],rot[0,0]))
        z=self.env.cfg["scene"]["table_top"]+self.cfg.grasp_above_table
        xyz=np.r_[pose[:2],z]
        self.grasp_xyz=xyz.copy();self.pre_xyz=xyz+[0,0,self.cfg.approach_rise]
        candidates=[];errors=[]
        for k in range(4):
            yaw=cube_yaw+k*np.pi/2
            yaw=float(np.arctan2(np.sin(yaw),np.cos(yaw)))
            try:
                grasp=self.ik.solve(xyz,yaw,seed=self.last_action)["action"]
                pre=self.ik.solve(xyz+[0,0,self.cfg.approach_rise],yaw,seed=grasp)["action"]
                self.ik.solve(xyz+[0,0,self.cfg.lift_rise],yaw,seed=grasp)
                cost=float(np.linalg.norm(pre[:5]-self.last_action[:5])+.2*abs(grasp[4]))
                candidates.append((cost,yaw,grasp,pre))
            except IKError as exc: errors.append(str(exc))
        if not candidates:raise IKError("No symmetric cube grasp feasible: "+"; ".join(errors))
        _,yaw,grasp,pre=min(candidates,key=lambda x:x[0])
        return yaw,grasp,pre

    def move(self,goal,seconds,phase):
        if self.ended:return
        self.phase=phase;self.monitor.phase=phase
        start=self.env.data.qpos[self.env.qpos_indices].copy()
        goal=np.clip(np.asarray(goal,dtype=float),self.env.action_space.low,self.env.action_space.high)
        n=max(1,round(seconds/self.env.control_dt),
              int(np.ceil(1.5*np.max(np.abs(goal[:5]-start[:5]))/self.cfg.arm_step_limit)))
        maximum=self.ik.check_joint_path(start,goal,n)
        self.monitor.max_planned_penetration=max(self.monitor.max_planned_penetration,maximum)
        for k in range(1,n+1):
            t=k/n;blend=3*t*t-2*t*t*t
            self.tick(start+(goal-start)*blend)
            if self.ended:break

    def hold(self,action,seconds,phase):
        if self.ended:return
        self.phase=phase;self.monitor.phase=phase
        for _ in range(max(1,round(seconds/self.env.control_dt))):
            self.tick(action)
            if self.ended:break

    def tick(self,action):
        jump=float(np.max(np.abs(action-self.last_action)))
        self.monitor.max_joint_jump=max(self.monitor.max_joint_jump,jump)
        self.monitor.max_arm_joint_jump=max(self.monitor.max_arm_joint_jump,float(np.max(np.abs(action[:5]-self.last_action[:5]))))
        self.monitor.max_gripper_jump=max(self.monitor.max_gripper_jump,float(abs(action[-1]-self.last_action[-1])))
        obs,reward,terminated,truncated,info=self.env.step(action)
        self.steps+=1;self.last_action=np.asarray(action).copy()
        self.last_obs=obs;self.last_info=info
        self.ended=terminated or truncated;self.env_success=bool(info["is_success"])
        if self.frame_callback:self.frame_callback(obs,info,self.phase)
        if self.monitor.numeric_failure:raise RuntimeError("numerical state/warning failure")
        if self.monitor.max_penetration>self.cfg.severe_penetration_m:
            raise RuntimeError("severe robot/table/self penetration")
        if self.monitor.max_cube_table_penetration>self.cfg.severe_penetration_m:
            raise RuntimeError("severe cube/table penetration")
        if self.monitor.dropped:raise RuntimeError("unintentional loss of physical grasp")

    def at_pose(self,xyz,yaw):
        current=self.env.data.site("gripperframe")
        error=np.linalg.norm(current.xpos-np.asarray(xyz))
        relative=grasp_rotation(yaw)@current.xmat.reshape(3,3).T
        angle=np.arccos(np.clip((np.trace(relative)-1)/2,-1,1))
        return bool(error<.003 and angle<.05)

    def finish_stage(self,phase,passed=True):
        self.stages[phase]=bool(passed)
        item={"stage":phase,"passed":bool(passed),"time_s":float(self.env.data.time),
              "cube_xyz":self.env.data.xpos[self.env.cube_body_id].tolist(),
              "site_xyz":self.env.data.site("gripperframe").xpos.tolist(),
              "bilateral":bool(self.monitor.bilateral),"clearance_m":self.monitor.clearance,
              "finger_forces_N":[self.monitor.force_fixed,self.monitor.force_moving]}
        self.stage_records.append(item)
        if self.verbose:print(item,flush=True)
        if not passed:raise RuntimeError(f"{phase}: physical stage criterion failed")
