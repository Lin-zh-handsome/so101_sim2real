"""Replay stored actuator commands without calling the expert to generate actions."""
from _rendering import configure_rendering
configure_rendering()
import argparse,json
from pathlib import Path
import numpy as np
from so101_sim2real.dataset import HDF5Demonstrations,snapshot,POLICY_KEYS
from so101_sim2real.expert import MonitoredSO101Env,ExpertConfig,PhysicsMonitor

def replay_one(reader,episode_id,env,cfg):
    from so101_sim2real.dataset import replay_transition_sequence
    def setup(environment):environment.monitor=PhysicsMonitor(environment,cfg)
    def before(environment,phase):environment.monitor.phase=phase
    def success(environment,info):
        physical=environment.monitor.summary()
        return (info["is_success"] and physical["grasp_lift_verified"] and not physical["dropped"]
            and not physical["numeric_failure"] and physical["max_robot_penetration_m"]<=cfg.severe_penetration_m
            and physical["max_cube_table_penetration_m"]<=cfg.severe_penetration_m)
    env.monitor=None
    try:
        row=replay_transition_sequence(reader,episode_id,env,after_reset=setup,
            before_action=before,strict_success=success)
        row["max_abs_cube_pose_error"]=row.pop("max_abs_object_pose_error")
        return row
    finally:env.monitor=None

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
