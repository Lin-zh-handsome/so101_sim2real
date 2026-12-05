"""USB-A insertion with physical pregrasp, synchronized cameras and sparse reward."""
import math
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from .env import SO101PickPlaceEnv
from .config import ROOT, JOINT_NAMES, load_config
from .usb_scene import build_usb_scene
from .kinematics import GraspIK, grasp_rotation

def wrapped(angle):
    return float(np.arctan2(np.sin(angle),np.cos(angle)))

class SO101USBInsertionEnv(SO101PickPlaceEnv):
    def __init__(self, config_path=None, overrides=None, render_mode=None):
        gym.Env.__init__(self)
        self.cfg=load_config(config_path or ROOT/"configs/usb_insertion.yaml",overrides)
        self.render_mode=render_mode
        if render_mode not in (None,"rgb_array","human"):
            raise ValueError("Unsupported render mode")
        self.metadata=dict(self.metadata,render_fps=self.cfg["physics"]["control_hz"])
        self.model=mujoco.MjModel.from_xml_string(build_usb_scene(self.cfg))
        self.data=mujoco.MjData(self.model)
        self.joint_ids=np.array([self.model.joint(n).id for n in JOINT_NAMES])
        self.qpos_indices=self.model.jnt_qposadr[self.joint_ids].copy()
        self.dof_indices=self.model.jnt_dofadr[self.joint_ids].copy()
        self.actuator_ids=np.array([self.model.actuator(n).id for n in JOINT_NAMES])
        self.joint_ranges=self.model.jnt_range[self.joint_ids].copy()
        self.control_ranges=self.model.actuator_ctrlrange[self.actuator_ids].copy()
        low=np.maximum(self.joint_ranges[:,0],self.control_ranges[:,0])
        high=np.minimum(self.joint_ranges[:,1],self.control_ranges[:,1])
        self.action_space=spaces.Box(low.astype(np.float32),high.astype(np.float32))
        h,w=self.cfg["image"]["height"],self.cfg["image"]["width"]
        self.observation_space=spaces.Dict({
            "top_rgb":spaces.Box(0,255,(h,w,3),np.uint8),
            "wrist_rgb":spaces.Box(0,255,(h,w,3),np.uint8),
            "robot_state":spaces.Box(-np.inf,np.inf,(6,),np.float32)})
        self.frame_skip=round(1/self.cfg["physics"]["control_hz"]/self.model.opt.timestep)
        self.control_dt=self.frame_skip*self.model.opt.timestep
        self.plug_body_id=self.model.body("usb_plug").id
        self.fixture_body_id=self.model.body("usb_fixture").id
        self.socket_body_id=self.model.body("usb_socket").id
        jid=self.model.joint("usb_plug_free").id
        self.plug_qpos=int(self.model.jnt_qposadr[jid])
        self.plug_dof=int(self.model.jnt_dofadr[jid])
        self.plug_geom_ids={i for i in range(self.model.ngeom)
            if self.model.geom_bodyid[i]==self.plug_body_id}
        self.socket_geom_ids={i for i in range(self.model.ngeom)
            if self.model.geom_bodyid[i] in (self.fixture_body_id,self.socket_body_id)}
        self.table_geom_id=self.model.geom("table").id
        self.robot_geom_ids=set(range(self.model.ngeom))-self.plug_geom_ids-self.socket_geom_ids-{self.table_geom_id}
        self.fixed_body_id=self.model.body("gripper").id
        self.moving_body_id=self.model.body("moving_jaw_so101_v1").id
        self.ik=GraspIK(self)
        self._renderer=self._viewer=None
        self._steps=self._stable_steps=0
        self._needs_reset=True
        self.max_robot_penetration=self.max_socket_penetration=self.max_socket_force=0.
        self.grasp_lost=False
        self._monitoring_physics=False
        self.monitored_physics_steps=0
        self.first_grasp_loss_time=None
        self.initialization={}

    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=seed)
        options=options or {};uc=self.cfg["usb"]
        mujoco.mj_resetData(self.model,self.data)
        randomize=bool(options.get("randomize",True))
        xy=np.array(options.get("socket_xy",self.np_random.uniform(
                [uc["socket_x"][0],uc["socket_y"][0]],[uc["socket_x"][1],uc["socket_y"][1]])
            if randomize else uc["socket_xy"]),dtype=float)
        offset=np.array(options.get("alignment_xy",self.np_random.uniform(-uc["position_error"],uc["position_error"],2)
            if randomize else [0,0]),dtype=float)
        yaw_error=float(options.get("alignment_yaw",self.np_random.uniform(-uc["yaw_error"],uc["yaw_error"])
            if randomize else 0))
        self.model.body_pos[self.fixture_body_id,:2]=xy
        socket_yaw=uc["socket_yaw"]
        self.model.body_quat[self.fixture_body_id]=[math.cos(socket_yaw/2),0,0,math.sin(socket_yaw/2)]
        rsite=grasp_rotation(socket_yaw+np.pi/2+yaw_error)
        tip=np.r_[xy+offset,self.cfg["scene"]["table_top"]+uc["fixture_height"]+.005+uc["initial_gap"]]
        grip_offset=np.asarray(uc["initial_grip_offset"])
        site_xyz=tip-rsite@(grip_offset+np.array([.022,0,0]))
        action=self.ik.solve(site_xyz,socket_yaw+np.pi/2+yaw_error,seed=self.cfg["robot"]["home"])["action"]
        self.data.qpos[self.qpos_indices]=action
        self.data.ctrl[self.actuator_ids]=action
        mujoco.mj_forward(self.model,self.data)
        s=self.data.site("gripperframe");r=s.xmat.reshape(3,3).copy()
        rp=np.column_stack([-r[:,1],r[:,2],-r[:,0]])
        if options.get("reverse_plug",False):
            rp=rp@np.diag([-1.,-1.,1.])
        center=s.xpos+r@grip_offset
        origin=center-rp@np.array([0,0,.016])
        quat=np.zeros(4);mujoco.mju_mat2Quat(quat,rp.ravel())
        self.data.qpos[self.plug_qpos:self.plug_qpos+7]=np.r_[origin,quat]
        # Begin at first moving-jaw contact. No weld, equality, mocap or attachment.
        candidates=[]
        for q in np.linspace(.7,-.17,175):
            self.data.qpos[self.qpos_indices[-1]]=q
            mujoco.mj_forward(self.model,self.data)
            distances=[]
            for c in self.data.contact:
                bodies={int(self.model.geom_bodyid[c.geom1]),int(self.model.geom_bodyid[c.geom2])}
                if self.plug_body_id in bodies and self.moving_body_id in bodies:
                    distances.append(float(c.dist))
            if distances:candidates.append((abs(min(distances)+.00005),q))
        if not candidates:raise RuntimeError("No physical pregrasp contact")
        self.data.qpos[self.qpos_indices[-1]]=min(candidates)[1]
        self.data.ctrl[self.actuator_ids[-1]]=self.cfg["robot"]["gripper_closed"]
        mujoco.mj_forward(self.model,self.data)
        for _ in range(round(uc["grasp_settle_seconds"]/self.model.opt.timestep)):
            mujoco.mj_step(self.model,self.data)
        mujoco.mj_forward(self.model,self.data)
        self.data.time=0.
        self._steps=self._stable_steps=0;self._needs_reset=False
        self.max_robot_penetration=self.max_socket_penetration=self.max_socket_force=0.
        self.grasp_lost=False
        self._monitoring_physics=False
        self.monitored_physics_steps=0
        self.first_grasp_loss_time=None
        metrics=self._success_metrics()
        if not metrics["bilateral_grasp"]:
            raise RuntimeError("Initial physical pregrasp did not settle")
        self.initialization={"seed":int(seed) if seed is not None else None,
            "socket_xy":xy.tolist(),"alignment_xy":offset.tolist(),"alignment_yaw":yaw_error,
            "reverse_plug":bool(options.get("reverse_plug",False)),
            "actual_tip":self.data.site("usb_tip").xpos.tolist(),
            "finger_forces_N":metrics["finger_forces_N"]}
        return self._observation(),self._info(metrics,False)

    def _success_metrics(self):
        d=self.data;m=self.model
        plug=d.body("usb_plug");socket=d.body("usb_socket")
        rs=socket.xmat.reshape(3,3);rp=plug.xmat.reshape(3,3)
        local=rs.T@(d.site("usb_tip").xpos-d.site("usb_entry").xpos)
        relative=rs.T@rp
        angle=float(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1)))
        ff=fm=contact_force=0.;robot_pen=socket_pen=0.
        for i,c in enumerate(d.contact):
            if c.dist>0:continue
            a,b=int(c.geom1),int(c.geom2)
            if a in self.plug_geom_ids or b in self.plug_geom_ids:
                other=b if a in self.plug_geom_ids else a
                if other in self.robot_geom_ids or other in self.socket_geom_ids:
                    force=np.zeros(6);mujoco.mj_contactForce(m,d,i,force)
                    body=m.geom_bodyid[other]
                    if body==self.fixed_body_id:ff+=max(0.,float(force[0]))
                    if body==self.moving_body_id:fm+=max(0.,float(force[0]))
                    if other in self.robot_geom_ids and body not in (self.fixed_body_id,self.moving_body_id):
                        robot_pen=max(robot_pen,float(-c.dist))
                    if other in self.socket_geom_ids:
                        socket_pen=max(socket_pen,float(-c.dist))
                        contact_force+=float(np.linalg.norm(force[:3]))
            elif a in self.robot_geom_ids or b in self.robot_geom_ids:
                robot_pen=max(robot_pen,float(-c.dist))
        self.max_robot_penetration=max(self.max_robot_penetration,robot_pen)
        self.max_socket_penetration=max(self.max_socket_penetration,socket_pen)
        self.max_socket_force=max(self.max_socket_force,contact_force)
        bilateral=min(ff,fm)>=self.cfg["usb"]["minimum_grip_force"]
        if self._monitoring_physics and not bilateral:
            self.grasp_lost=True
            if self.first_grasp_loss_time is None:self.first_grasp_loss_time=float(d.time)
        velocity=d.qvel[self.plug_dof:self.plug_dof+6]
        linear=float(np.linalg.norm(velocity[:3]));angular=float(np.linalg.norm(velocity[3:]))
        uc=self.cfg["usb"]
        numeric=not(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() and np.isfinite(d.qacc).all()) or bool(np.any(d.warning.number))
        valid=(uc["success_depth"]<=-local[2]<=uc["maximum_depth"] and
            np.linalg.norm(local[:2])<=uc["lateral_tolerance"] and angle<=uc["orientation_tolerance"] and
            linear<=uc["linear_speed"] and angular<=uc["angular_speed"] and bilateral and
            not self.grasp_lost and not numeric and self.max_robot_penetration<=.002 and
            self.max_socket_penetration<=uc["maximum_contact_penetration"])
        return {"insertion_depth_m":float(-local[2]),"lateral_error_m":float(np.linalg.norm(local[:2])),
            "orientation_error_rad":angle,"yaw_error_rad":float(np.arctan2(relative[1,0],relative[0,0])),
            "plug_linear_speed":linear,"plug_angular_speed":angular,
            "bilateral_grasp":bool(bilateral),"finger_forces_N":[ff,fm],
            "socket_contact_force_N":contact_force,"max_socket_force_N":self.max_socket_force,
            "max_robot_penetration_m":self.max_robot_penetration,
            "max_socket_penetration_m":self.max_socket_penetration,
            "grasp_lost":bool(self.grasp_lost),"numeric_failure":bool(numeric),"valid_insertion":bool(valid),
            "monitored_physics_steps":self.monitored_physics_steps,
            "first_grasp_loss_time_s":self.first_grasp_loss_time}

    def step(self,action):
        if self._needs_reset:raise gym.error.ResetNeeded("Call reset before stepping")
        raw=np.asarray(action,dtype=float)
        if raw.shape!=(6,) or not np.isfinite(raw).all():raise ValueError("Expected six finite absolute joint targets")
        clipped=np.clip(raw,self.action_space.low,self.action_space.high)
        self.data.ctrl[self.actuator_ids]=clipped
        self._monitoring_physics=True
        try:
            for _ in range(self.frame_skip):
                mujoco.mj_step(self.model,self.data);mujoco.mj_forward(self.model,self.data)
                self.monitored_physics_steps+=1
                metrics=self._success_metrics()
                self._stable_steps=self._stable_steps+1 if metrics["valid_insertion"] else 0
        finally:
            self._monitoring_physics=False
        self._steps+=1
        success=self._stable_steps*self.model.opt.timestep+1e-10>=self.cfg["usb"]["stable_seconds"]
        term=bool(success);trunc=bool(self._steps>=self.cfg["episode"]["max_steps"] and not term)
        self._needs_reset=term or trunc
        info=self._info(metrics,bool(np.any(clipped!=raw)));info["is_success"]=bool(success)
        return self._observation(),float(success),term,trunc,info

    def diagnostics(self):
        return {"plug_pose":self.data.qpos[self.plug_qpos:self.plug_qpos+7].copy(),
            "tip":self.data.site("usb_tip").xpos.copy(),"entry":self.data.site("usb_entry").xpos.copy(),
            "initialization":self.initialization,**self._success_metrics()}
