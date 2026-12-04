"""Aligned transition capture and episode-based HDF5 access."""
from pathlib import Path
import json
import numpy as np
import h5py
from .expert import MonitoredSO101Env

POLICY_KEYS=("top_rgb","wrist_rgb","robot_state")
SENSOR_KEYS=("top_rgb","wrist_rgb","robot_state")

def snapshot(env):
    pose=env.diagnostics()["cube_pose"]
    rot=env.data.xmat[env.cube_body_id].reshape(3,3)
    half=env.cfg["scene"]["cube_size"]/2
    bottom=pose[2]-half*np.abs(rot[2]).sum()
    monitor=env.monitor
    return {"cube_pose":pose.copy(),"cube_velocity":env.diagnostics()["cube_velocity"],
            "bottom_clearance":float(bottom-env.cfg["scene"]["table_top"]),
            "bilateral_contact":bool(monitor.bilateral) if monitor else False,
            "grasp_lift_verified":bool(monitor.grasp_verified) if monitor else False,
            "dropped":bool(monitor.dropped) if monitor else False,
            "numeric_failure":bool(monitor.numeric_failure) if monitor else False,
            "finger_forces":np.array([monitor.force_fixed,monitor.force_moving]) if monitor else np.zeros(2)}

class EpisodeTrace:
    def __init__(self,env,obs,info):
        self.observations={k:[] for k in POLICY_KEYS}
        self.timestamps=[];self.sensor_timestamps=[];self.diagnostics={}
        self.actions=[];self.rewards=[];self.terminated=[];self.truncated=[]
        self.phases=[];self.action_timestamps=[];self.action_clipped=[]
        self.pre_step_checks=0;self.applied_control_checks=0
        self.pending=None
        self.append_observation(env,obs,info)

    def append_observation(self,env,obs,info):
        for key in POLICY_KEYS:self.observations[key].append(np.array(obs[key],copy=True))
        self.timestamps.append(float(info["sim_time"]))
        self.sensor_timestamps.append([info["observation_timestamps"][k] for k in SENSOR_KEYS])
        for key,value in snapshot(env).items():
            self.diagnostics.setdefault(key,[]).append(np.array(value,copy=True))

    def before_step(self,env,action):
        # Capture/verify o_t BEFORE executing a_t. No post-step frame callback is used.
        assert self.pending is None and len(self.timestamps)==len(self.actions)+1
        assert self.timestamps[-1]==float(env.data.time)
        assert np.array_equal(self.observations["robot_state"][-1],
                              env.data.qpos[env.qpos_indices].astype(np.float32))
        requested=np.asarray(action,dtype=np.float64)
        self.pending={"expected_ctrl":np.clip(requested,env.action_space.low,env.action_space.high),
                      "time":float(env.data.time),
                      "phase":env.monitor.phase if env.monitor is not None else "unknown"}
        self.pre_step_checks+=1

    def after_step(self,env,obs,reward,terminated,truncated,info):
        pending=self.pending
        # This is the actual command held by the named position actuators, not q_(t+1).
        applied=env.data.ctrl[env.actuator_ids].astype(np.float64).copy()
        assert np.array_equal(applied,pending["expected_ctrl"])
        assert abs(float(info["sim_time"])-pending["time"]-env.control_dt)<1e-9
        self.applied_control_checks+=1
        self.actions.append(applied);self.rewards.append(float(reward))
        self.terminated.append(bool(terminated));self.truncated.append(bool(truncated))
        self.phases.append(pending["phase"]);self.action_timestamps.append(pending["time"])
        self.action_clipped.append(bool(info["action_clipped"]))
        self.append_observation(env,obs,info)
        self.pending=None

class RecordingSO101Env(MonitoredSO101Env):
    """Read-only recorder around the unmodified P2 expert execution interface."""
    def reset(self,*,seed=None,options=None):
        obs,info=super().reset(seed=seed,options=options)
        self.trace=EpisodeTrace(self,obs,info)
        return obs,info

    def step(self,action):
        self.trace.before_step(self,action)
        output=super().step(action)
        self.trace.after_step(self,*output)
        return output

class DemonstrationWriter:
    def __init__(self,path,manifest):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.file=h5py.File(self.path,"x")
        self.file.attrs["schema"]="so101-p3-v1"
        self.file.attrs["manifest_json"]=json.dumps(manifest)
        self.file.attrs["action_units"]="radians"
        self.file.attrs["action_source"]="actual data.ctrl for named actuators after env.step"
        self.file.attrs["observation_rule"]="o_t captured before a_t; retain final o_T"
        self.episodes=self.file.create_group("episodes")
        self.split_ids={};self.entries=[]

    def append(self,trace,result,split,source_commit):
        assert result["success"]
        t=len(trace.actions)
        assert len(trace.timestamps)==t+1 and t==result["control_steps"]
        assert trace.pre_step_checks==trace.applied_control_checks==t
        episode_id=f"episode_{len(self.entries):06d}"
        group=self.episodes.create_group(episode_id)
        obs_group=group.create_group("observations")
        for key in POLICY_KEYS:
            data=np.stack(trace.observations[key])
            options={"compression":"gzip","compression_opts":1}
            if key.endswith("_rgb"):options["chunks"]=(1,*data.shape[1:])
            obs_group.create_dataset(key,data=data,**options)
        obs_group.create_dataset("timestamp",data=np.asarray(trace.timestamps,dtype=np.float64))
        group.create_dataset("actions",data=np.asarray(trace.actions,dtype=np.float64))
        group.create_dataset("rewards",data=np.asarray(trace.rewards,dtype=np.float32))
        group.create_dataset("terminated",data=np.asarray(trace.terminated,dtype=np.bool_))
        group.create_dataset("truncated",data=np.asarray(trace.truncated,dtype=np.bool_))
        diagnostic=group.create_group("diagnostics")
        for key,value in trace.diagnostics.items():diagnostic.create_dataset(key,data=np.asarray(value))
        diagnostic.create_dataset("phase",data=np.asarray(trace.phases,dtype=h5py.string_dtype("utf-8")))
        diagnostic.create_dataset("action_timestamp",data=np.asarray(trace.action_timestamps,dtype=np.float64))
        diagnostic.create_dataset("sensor_timestamps",data=np.asarray(trace.sensor_timestamps,dtype=np.float64))
        diagnostic.create_dataset("action_clipped",data=np.asarray(trace.action_clipped,dtype=np.bool_))
        group.attrs.update({"seed":result["seed"],"split":split,"num_actions":t,
                            "strict_success":True,"expert_result_json":json.dumps(result),
                            "pre_step_checks":trace.pre_step_checks,
                            "actual_control_checks":trace.applied_control_checks,
                            "source_commit":source_commit})
        initial=np.asarray(trace.diagnostics["cube_pose"][0])
        w,x,y,z=initial[3:]
        yaw=float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
        entry={"episode_id":episode_id,"seed":result["seed"],"split":split,"actions":t,
               "observations":t+1,"duration_s":trace.timestamps[-1],"strict_success":True,
               "initial_cube_pose":initial.tolist(),"initial_yaw_rad":yaw,
               "pre_step_checks":trace.pre_step_checks,"actual_control_checks":trace.applied_control_checks}
        self.entries.append(entry);self.split_ids.setdefault(split,[]).append(episode_id)
        self.file.flush()
        return entry

    def close(self,manifest):
        splits=self.file.create_group("splits")
        for name,ids in self.split_ids.items():
            splits.create_dataset(name,data=np.asarray(ids,dtype=h5py.string_dtype("utf-8")))
        self.file.attrs["manifest_json"]=json.dumps(manifest)
        self.file.close()

class HDF5Demonstrations:
    """Episode reader whose policy-facing observations explicitly exclude diagnostics."""
    def __init__(self,path):
        self.file=h5py.File(path,"r")

    @property
    def manifest(self):return json.loads(self.file.attrs["manifest_json"])

    def episode_ids(self,split=None):
        if split is None:return list(self.file["episodes"].keys())
        return self.file["splits"][split].asstr()[:].tolist()

    def read_episode(self,episode_id):
        group=self.file["episodes"][episode_id]
        return {"observations":{k:group["observations"][k][:] for k in POLICY_KEYS},
                "timestamp":group["observations/timestamp"][:],
                **{k:group[k][:] for k in ("actions","rewards","terminated","truncated")},
                "seed":int(group.attrs["seed"]),"split":str(group.attrs["split"])}

    def transition(self,episode_id,index):
        group=self.file["episodes"][episode_id]
        if not 0<=index<len(group["actions"]):raise IndexError(index)
        return {"observation":{k:group["observations"][k][index] for k in POLICY_KEYS},
                "action":group["actions"][index],"reward":float(group["rewards"][index]),
                "next_observation":{k:group["observations"][k][index+1] for k in POLICY_KEYS},
                "terminated":bool(group["terminated"][index]),"truncated":bool(group["truncated"][index])}

    def close(self):self.file.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def validate_dataset(path,report_path=None):
    errors=[];rows=[];total=0;image_frames=0;clip_checks=0;pre_checks=0
    splits={};seen_seeds=set();seen_ids=set();constant_frames=0
    with HDF5Demonstrations(path) as reader:
        manifest=reader.manifest
        low=np.asarray(manifest["action_low"]);high=np.asarray(manifest["action_high"])
        future=set(manifest["protocol"]["future_test_seeds"])
        ids=reader.episode_ids()
        for split in reader.file["splits"]:
            members=reader.episode_ids(split);splits[split]=len(members)
            if seen_ids.intersection(members):errors.append("Episode overlap between splits")
            seen_ids.update(members)
        if seen_ids!=set(ids):errors.append("Split index mismatch")
        for episode_id in ids:
            group=reader.file["episodes"][episode_id]
            seed=int(group.attrs["seed"]);split=str(group.attrs["split"])
            if seed in seen_seeds or seed in future or 31000<=seed<=31099:
                errors.append(f"{episode_id}: reused/reserved seed")
            seen_seeds.add(seed)
            cfg=manifest["protocol"][split]
            if seed not in cfg["primary_seeds"]+cfg["reserve_seeds"]:
                errors.append(f"{episode_id}: seed outside predeclared split")
            t=len(group["actions"]);total+=t
            try:
                assert t>0
                for key in POLICY_KEYS:
                    dataset=group["observations"][key]
                    shape=(t+1,128,128,3) if key.endswith("_rgb") else (t+1,6)
                    assert dataset.shape==shape,(key,dataset.shape,shape)
                    assert dataset.dtype==(np.dtype("uint8") if key.endswith("_rgb") else np.dtype("float32"))
                    if key.endswith("_rgb"):
                        for start in range(0,t+1,32):
                            batch=dataset[start:start+32]
                            constant_frames+=int(np.sum(np.ptp(batch.reshape(len(batch),-1),axis=1)==0))
                            image_frames+=len(batch)
                    else:assert np.isfinite(dataset[:]).all()
                timestamp=group["observations/timestamp"][:]
                assert timestamp.shape==(t+1,) and np.isfinite(timestamp).all()
                assert timestamp[0]==0 and np.allclose(np.diff(timestamp),.05,rtol=0,atol=1e-9)
                assert abs(timestamp[-1]-t*.05)<1e-9
                action=group["actions"][:]
                assert action.shape==(t,6) and action.dtype==np.float64 and np.isfinite(action).all()
                assert np.all(action>=low-1e-10) and np.all(action<=high+1e-10)
                rewards=group["rewards"][:];terminated=group["terminated"][:];truncated=group["truncated"][:]
                assert rewards.shape==terminated.shape==truncated.shape==(t,)
                assert np.all(rewards[:-1]==0) and rewards[-1]==1
                assert not terminated[:-1].any() and terminated[-1] and not truncated.any()
                assert group["diagnostics/phase"].shape==(t,)
                assert np.array_equal(group["diagnostics/action_timestamp"][:],timestamp[:-1])
                assert np.array_equal(group["diagnostics/sensor_timestamps"][:],np.repeat(timestamp[:,None],3,axis=1))
                assert int(group.attrs["pre_step_checks"])==int(group.attrs["actual_control_checks"])==t
                result=json.loads(group.attrs["expert_result_json"])
                assert result["success"] and result["grasp_lift_verified"] and not result["dropped"]
                assert not result["numeric_failure"] and result["max_robot_penetration_m"]<=.002
                assert result["max_cube_table_penetration_m"]<=.002 and all(result["stages"].values())
                assert bool(group.attrs["strict_success"])
                assert len(group["diagnostics/cube_pose"])==t+1
                pre_checks+=int(group.attrs["pre_step_checks"]);clip_checks+=int(group.attrs["actual_control_checks"])
                rows.append({"episode_id":episode_id,"seed":seed,"split":split,"actions":t,"observations":t+1})
            except (AssertionError,KeyError,ValueError) as exc:
                errors.append(f"{episode_id}: {exc}")
        if constant_frames:errors.append(f"Constant image frames: {constant_frames}")
    report={"passed":not errors,"episodes":len(rows),"split_counts":splits,"actions":total,
            "observations":sum(r["observations"] for r in rows),"rgb_images_read":image_frames,
            "constant_image_frames":constant_frames,"pre_step_alignment_checks":pre_checks,
            "actual_clipped_control_checks":clip_checks,"unique_seeds":len(seen_seeds),
            "errors":errors}
    if report_path:Path(report_path).write_text(json.dumps(report,indent=2)+"\n")
    if errors:raise ValueError(json.dumps(report))
    return report
