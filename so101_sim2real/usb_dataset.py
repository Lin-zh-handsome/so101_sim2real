"""USB adapters for the existing P3 transition trace, HDF5 writer and integrity checker."""
import json
import numpy as np
from .dataset import EpisodeTrace,DemonstrationWriter,validate_dataset
from .usb_env import SO101USBInsertionEnv

def usb_snapshot(env):
    m=env._success_metrics()
    return {"plug_pose":env.data.qpos[env.plug_qpos:env.plug_qpos+7].copy(),
        "plug_velocity":env.data.qvel[env.plug_dof:env.plug_dof+6].copy(),
        "socket_pose":np.r_[env.data.body("usb_socket").xpos,env.data.body("usb_socket").xquat],
        "tip":env.data.site("usb_tip").xpos.copy(),"entry":env.data.site("usb_entry").xpos.copy(),
        **{k:m[k] for k in ["insertion_depth_m","lateral_error_m","orientation_error_rad",
            "yaw_error_rad","socket_contact_force_N","finger_forces_N","grasp_lost",
            "numeric_failure","bilateral_grasp","monitored_physics_steps",
            "max_robot_penetration_m","max_socket_penetration_m"]},
        "stable_duration":env._stable_steps*env.model.opt.timestep}

class RecordingUSBEnv(SO101USBInsertionEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.phase_provider=lambda:"reset"
    def reset(self,*,seed=None,options=None):
        obs,info=super().reset(seed=seed,options=options)
        self.trace=EpisodeTrace(self,obs,info,snapshot_fn=usb_snapshot,
            phase_fn=lambda env:env.phase_provider())
        return obs,info
    def step(self,action):
        self.trace.before_step(self,action)
        result=super().step(action)
        self.trace.after_step(self,*result)
        return result

def usb_entry_metadata(trace,result):
    init=result["initialization"]
    return {"initial_plug_pose":np.asarray(trace.diagnostics["plug_pose"][0]).tolist(),
        "socket_xy":init["socket_xy"],"initial_requested_xy_error":init["alignment_xy"],
        "initial_requested_yaw_error":init["alignment_yaw"],
        "initial_actual_tip":init["actual_tip"]}

def validate_usb_episode(group,result):
    cfg=json.loads(group.file.attrs["manifest_json"])["environment_config"]
    uc=cfg["usb"];n=len(group["actions"])
    assert result["success"] and result["is_success"] and all(result["stages"].values())
    assert not result["grasp_lost"] and not result["numeric_failure"]
    assert result["max_robot_penetration_m"]<=.002
    assert result["max_socket_penetration_m"]<=uc["maximum_contact_penetration"]
    assert uc["success_depth"]<=result["insertion_depth_m"]<=uc["maximum_depth"]
    assert result["lateral_error_m"]<=uc["lateral_tolerance"]
    assert result["orientation_error_rad"]<=uc["orientation_tolerance"]
    assert result["stable_duration"]+1e-9>=uc["stable_seconds"]
    for key in ["plug_pose","socket_pose","insertion_depth_m","lateral_error_m",
                "orientation_error_rad","socket_contact_force_N","finger_forces_N"]:
        assert len(group["diagnostics"][key])==n+1
        assert np.isfinite(group["diagnostics"][key][:]).all()
    assert not group["diagnostics/grasp_lost"][:].any()
    assert not group["diagnostics/numeric_failure"][:].any()
    physics_per_control=round(1/cfg["physics"]["control_hz"]/cfg["physics"]["timestep"])
    assert np.array_equal(group["diagnostics/monitored_physics_steps"][:],
        np.arange(n+1)*physics_per_control)
    assert n<=cfg["episode"]["max_steps"]

def validate_usb_dataset(path,report_path=None):
    return validate_dataset(path,report_path,episode_validator=validate_usb_episode)
