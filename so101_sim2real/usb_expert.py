"""Measured-tip feedback plus the existing five-axis IK; all commands use env.step."""
import numpy as np
from .kinematics import GraspIK,IKError

class USBInsertionExpert:
    def __init__(self,env,callback=None,verbose=False):
        self.env=env;self.ik=GraspIK(env);self.callback=callback;self.verbose=verbose

    def run(self,seed=91000,options=None):
        env=self.env;self.obs,self.info=env.reset(seed=seed,options=options)
        self.initial=env.initialization.copy();self.steps=0;self.ended=False;self.failure=None
        self.phase="align";self.stage_results={};self.actions=[];self.states=[self.obs["robot_state"].copy()]
        self.poses=[env.diagnostics()["plug_pose"]];self.metrics=[self.info.copy()]
        self.last_action=env.data.ctrl[env.actuator_ids].copy();self.integral=np.zeros(3)
        if self.callback:self.callback(self.obs,self.info,"initial",self.last_action)
        try:
            entry=env.data.site("usb_entry").xpos.copy()
            self.move_tip(entry+[0,0,.010],1.2,"approach")
            self.move_tip(entry+[0,0,.0008],1.2,"align")
            for _ in range(30):
                if self.ended:break
                self.servo(entry+[0,0,.0008],"align")
                if self.info["lateral_error_m"]<.00005 and self.info["orientation_error_rad"]<.006:break
            self.stage_results["alignment"]=bool(self.info["lateral_error_m"]<.00012 and self.info["orientation_error_rad"]<.012)
            if not self.stage_results["alignment"]:raise RuntimeError("Could not align within insertion tolerance")
            self.move_tip(entry-[0,0,.0046],3.5,"insert")
            self.stage_results["depth"]=bool(self.info["insertion_depth_m"]>=env.cfg["usb"]["success_depth"])
            for _ in range(40):
                if self.ended:break
                self.servo(entry-[0,0,.0046],"hold")
            self.stage_results["stable_hold"]=bool(self.info["is_success"])
        except (RuntimeError,ValueError,IKError) as exc:self.failure=str(exc)
        success=bool(self.info["is_success"] and not self.failure)
        if not success and self.failure is None:self.failure="Stable insertion criterion not reached"
        return {"seed":int(seed),"success":success,"steps":self.steps,"completion_time_s":float(env.data.time),
            "failure":self.failure,"failure_stage":None if success else self.phase,
            "initialization":self.initial,"stages":self.stage_results,**{
                k:v for k,v in self.info.items() if k not in ["observation_timestamps","step_count","action_clipped"]}}

    def move_tip(self,target,seconds,phase):
        start=self.env.data.site("usb_tip").xpos.copy()
        self.integral[:]=0.
        n=max(1,round(seconds/self.env.control_dt))
        for k in range(1,n+1):
            if self.ended:break
            t=k/n;blend=3*t*t-2*t*t*t
            self.servo(start+(np.asarray(target)-start)*blend,phase)
        self.stage_results[phase]=not self.info["numeric_failure"] and not self.info["grasp_lost"]

    def servo(self,target,phase):
        env=self.env;self.phase=phase
        site=env.data.site("gripperframe");rs=site.xmat.reshape(3,3)
        tip=env.data.site("usb_tip").xpos.copy()
        error=np.asarray(target)-tip
        if np.linalg.norm(error)<.002:
            self.integral=np.clip(self.integral+4.*env.control_dt*error,-.002,.002)
        target_site=site.xpos+1.2*error+self.integral
        # Estimate physical plug-to-finger yaw offset, then align the asymmetric tongue.
        rp=env.data.body("usb_plug").xmat.reshape(3,3)
        relative=rs.T@rp
        desired_site=env.data.body("usb_socket").xmat.reshape(3,3)@relative.T
        yaw=float(np.arctan2(desired_site[1,2],desired_site[0,2]))
        goal=self.ik.solve(target_site,yaw,seed=self.last_action)["action"]
        # Feed forward robot gravity through the same absolute-position command.
        kp=env.model.actuator_gainprm[env.actuator_ids[:5],0]
        goal[:5]+=env.data.qfrc_bias[env.dof_indices[:5]]/kp
        goal[-1]=env.cfg["robot"]["gripper_closed"]
        goal[:5]=np.clip(goal[:5],self.last_action[:5]-.04,self.last_action[:5]+.04)
        goal=np.clip(goal,env.action_space.low,env.action_space.high)
        self.obs,r,term,trunc,self.info=env.step(goal)
        self.last_action=env.data.ctrl[env.actuator_ids].copy()
        self.actions.append(self.last_action.copy());self.states.append(self.obs["robot_state"].copy())
        self.poses.append(env.diagnostics()["plug_pose"]);self.metrics.append(self.info.copy())
        self.steps+=1;self.ended=term or trunc
        if self.callback:self.callback(self.obs,self.info,phase,self.last_action)
        if self.verbose and (self.steps%10==0 or self.ended):
            print(phase,self.steps,{k:round(self.info[k],6) for k in
                ["insertion_depth_m","lateral_error_m","orientation_error_rad","socket_contact_force_N"]},flush=True)
        if self.info["numeric_failure"]:raise RuntimeError("MuJoCo numeric warning")
        if self.info["grasp_lost"]:raise RuntimeError("Physical grip lost")
        if self.info["max_robot_penetration_m"]>.002:raise RuntimeError("Severe robot contact penetration")
        if self.info["max_socket_penetration_m"]>env.cfg["usb"]["maximum_contact_penetration"]:
            raise RuntimeError("Excessive plug/socket contact penetration")
