"""Physical rejection cases and Gymnasium interface for USB insertion."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID","0")
import json
import numpy as np
from gymnasium.utils.env_checker import check_env
from so101_sim2real.config import ROOT
from so101_sim2real.usb_env import SO101USBInsertionEnv
from so101_sim2real.kinematics import GraspIK

def rejection_case(case,seed):
    env=SO101USBInsertionEnv();ik=GraspIK(env)
    try:
        obs,info=env.reset(seed=seed,options={"randomize":False,"reverse_plug":case=="reversed"})
        entry=env.data.site("usb_entry").xpos.copy()
        integral=np.zeros(3);last=env.data.ctrl[env.actuator_ids].copy()
        rewards=[];peak_force=0.;force_blocked=False
        def tick(target):
            nonlocal integral,last,info,peak_force
            tip=env.data.site("usb_tip").xpos.copy();site=env.data.site("gripperframe")
            error=np.asarray(target)-tip
            if np.linalg.norm(error)<.002:
                integral=np.clip(integral+4*env.control_dt*error,-.002,.002)
            desired=site.xpos+1.2*error+integral
            q=ik.solve(desired,0,seed=last)["action"]
            kp=env.model.actuator_gainprm[env.actuator_ids[:5],0]
            q[:5]+=env.data.qfrc_bias[env.dof_indices[:5]]/kp
            q[:5]=np.clip(q[:5],last[:5]-.04,last[:5]+.04)
            q[-1]=env.cfg["robot"]["gripper_closed"]
            obs,r,term,trunc,info=env.step(q);last=env.data.ctrl[env.actuator_ids].copy()
            rewards.append(r);peak_force=max(peak_force,info["socket_contact_force_N"])
            assert not info["numeric_failure"]
            assert not term and not trunc
        def move(target,n,stop_contact=False):
            nonlocal integral,force_blocked
            start=env.data.site("usb_tip").xpos.copy();integral[:]=0
            for k in range(1,n+1):
                t=k/n;b=3*t*t-2*t*t*t
                tick(start+(np.asarray(target)-start)*b)
                if stop_contact and info["socket_contact_force_N"]>=3.:
                    force_blocked=True;break
        offset=np.array([.008,0,0]) if case=="outside" else np.zeros(3)
        move(entry+offset+[0,0,.010],24)
        move(entry+offset+[0,0,.0008],24)
        move(entry+offset-[0,0,.002],60,stop_contact=case!="partial")
        if force_blocked:
            for _ in range(14):
                obs,r,term,trunc,info=env.step(last);rewards.append(r)
                peak_force=max(peak_force,info["socket_contact_force_N"])
                assert not term and not trunc
        else:
            for _ in range(20):tick(entry+offset-[0,0,.002])
        assert not any(rewards) and not info["is_success"]
        if case in ("reversed","outside"):
            assert force_blocked and peak_force>3.,(case,peak_force)
            assert info["insertion_depth_m"]<.0005,(case,info)
        else:
            assert .0015<info["insertion_depth_m"]<.0025,(case,info)
        if case=="reversed":assert info["orientation_error_rad"]>3.
        return {"case":case,"passed":True,"steps":len(rewards),
            "peak_socket_force_N":peak_force,"physically_blocked":force_blocked,**info}
    finally:env.close()

def main():
    out=ROOT/"experiments/usb_insertion_v1";results=[]
    for i,case in enumerate(["reversed","outside","partial"]):
        row=rejection_case(case,92000+i);results.append(row);print(json.dumps(row),flush=True)
    env=SO101USBInsertionEnv()
    try:
        check_env(env,skip_render_check=True)
        assert env.frame_skip==50 and env.model.opt.timestep==.001
        obs,info=env.reset(seed=92010)
        assert set(obs)=={"top_rgb","wrist_rgb","robot_state"}
        after=env.step(obs["robot_state"])
        assert abs(after[4]["sim_time"]-.05)<1e-10
        assert set(after[4]["observation_timestamps"].values())=={after[4]["sim_time"]}
        assert after[0]["top_rgb"].shape==(128,128,3)
        results.append({"case":"gymnasium_and_sensor_timing","passed":True,
            "physics_dt":.001,"control_dt":env.control_dt,"frame_skip":env.frame_skip,
            "observations":{"top_rgb":[128,128,3],"wrist_rgb":[128,128,3],"robot_state":[6]}})
    finally:env.close()
    (out/"negative_and_interface.json").write_text(json.dumps(results,indent=2)+"\n")
    print("USB negative/contact and interface checks passed",flush=True)

if __name__=="__main__":main()
