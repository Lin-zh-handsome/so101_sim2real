"""Replay stored actuator commands without calling the expert to generate actions."""
from _rendering import configure_rendering
configure_rendering()
import argparse,json
from pathlib import Path
import numpy as np
from so101_sim2real.dataset import HDF5Demonstrations,snapshot,POLICY_KEYS
from so101_sim2real.expert import MonitoredSO101Env,ExpertConfig,PhysicsMonitor

def replay_one(reader,episode_id,env,cfg):
    group=reader.file["episodes"][episode_id]
    seed=int(group.attrs["seed"]);actions=group["actions"][:]
    expected_state=group["observations/robot_state"][:]
    expected_time=group["observations/timestamp"][:]
    expected_cube=group["diagnostics/cube_pose"][:]
    phases=group["diagnostics/phase"].asstr()[:]
    env.monitor=None
    obs,info=env.reset(seed=seed)
    env.monitor=PhysicsMonitor(env,cfg)
    maxima={"robot_state":0.,"cube_pose":0.,"timestamp":0.,"image_pixel":0.}
    image_sum=0.;pixels=0
    def compare(index,observation,information):
        nonlocal image_sum,pixels
        maxima["robot_state"]=max(maxima["robot_state"],float(np.max(np.abs(observation["robot_state"]-expected_state[index]))))
        maxima["cube_pose"]=max(maxima["cube_pose"],float(np.max(np.abs(env.diagnostics()["cube_pose"]-expected_cube[index]))))
        maxima["timestamp"]=max(maxima["timestamp"],abs(float(information["sim_time"])-expected_time[index]))
        for key in ("top_rgb","wrist_rgb"):
            difference=np.abs(observation[key].astype(np.int16)-group["observations"][key][index].astype(np.int16))
            maxima["image_pixel"]=max(maxima["image_pixel"],float(difference.max()))
            image_sum+=float(difference.sum());pixels+=difference.size
    compare(0,obs,info)
    signals=True;ended=False
    for t,action in enumerate(actions):
        env.monitor.phase=str(phases[t])
        obs,reward,term,trunc,info=env.step(action)
        compare(t+1,obs,info)
        signals&=(reward==float(group["rewards"][t]) and term==bool(group["terminated"][t])
                  and trunc==bool(group["truncated"][t]))
        if term or trunc:
            ended=True
            if t!=len(actions)-1:signals=False
            break
    physical=env.monitor.summary();env.monitor=None
    true_success=(ended and info["is_success"] and physical["grasp_lift_verified"]
                  and not physical["dropped"] and not physical["numeric_failure"]
                  and physical["max_robot_penetration_m"]<=cfg.severe_penetration_m
                  and physical["max_cube_table_penetration_m"]<=cfg.severe_penetration_m)
    tolerance=reader.manifest["protocol"].get("replay_tolerances",{
        "robot_state_rad":1e-6,"cube_pose":1e-6,"timestamp_s":1e-9,
        "max_image_pixel_lsb":1,"mean_image_pixel_lsb":1e-5})
    state_consistent=(maxima["robot_state"]<=tolerance["robot_state_rad"] and maxima["cube_pose"]<=tolerance["cube_pose"]
                      and maxima["timestamp"]<=tolerance["timestamp_s"] and signals)
    image_consistent=(maxima["image_pixel"]<=tolerance["max_image_pixel_lsb"]
                      and image_sum/pixels<=tolerance["mean_image_pixel_lsb"])
    consistent=state_consistent and image_consistent
    return {"episode_id":episode_id,"seed":seed,"split":str(group.attrs["split"]),
            "success":bool(true_success),"consistent":bool(consistent),
            "state_consistent":bool(state_consistent),"image_comparison_passed":bool(image_consistent),
            "max_abs_robot_state_error_rad":maxima["robot_state"],
            "max_abs_cube_pose_error":maxima["cube_pose"],"max_abs_timestamp_error_s":maxima["timestamp"],
            "max_image_pixel_error":maxima["image_pixel"],"mean_image_pixel_error":image_sum/pixels,
            "reward_and_terminal_signals_match":bool(signals),"control_steps":len(actions),
            "completion_time_s":float(env.data.time)}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",type=Path);parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--all",action="store_true",help="Replay all pilot episodes")
    args=parser.parse_args()
    with HDF5Demonstrations(args.dataset) as reader:
        manifest=reader.manifest
        if args.all:ids=reader.episode_ids()
        else:
            selection=manifest["protocol"]["replay_selection"]
            rng=np.random.default_rng(selection["rng_seed"]);ids=[]
            for split in ("train","validation"):
                members=reader.episode_ids(split)
                ids.extend(rng.choice(members,size=selection[split],replace=False).tolist())
        env=MonitoredSO101Env(overrides=manifest["environment_config"])
        cfg=ExpertConfig(**manifest["expert_config"])
        try:
            rows=[replay_one(reader,episode_id,env,cfg) for episode_id in ids]
        finally:env.close()
    report={"passed":all(r["success"] and r["consistent"] for r in rows),
            "selection":"all pilot" if args.all else "predeclared stratified random 9 train + 1 validation, RNG 54000",
            "episodes":len(rows),"successes":sum(r["success"] for r in rows),
            "consistent_trajectories":sum(r["consistent"] for r in rows),"results":rows}
    args.report.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
    if not report["passed"]:raise SystemExit(1)
if __name__=="__main__":main()
