"""Evaluate the physical expert through the unchanged P1 step API."""
from _rendering import configure_rendering
configure_rendering()
import argparse,csv,json,time
from pathlib import Path
from collections import Counter
from dataclasses import asdict
import numpy as np
from so101_sim2real.expert import MonitoredSO101Env,ScriptedExpert,ExpertConfig,STAGES

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed-start",type=int,default=0)
    parser.add_argument("--count",type=int,default=5)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--verbose",action="store_true")
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    cfg=ExpertConfig()
    manifest={"seed_start":args.seed_start,"count":args.count,"seeds":list(range(args.seed_start,args.seed_start+args.count)),
              "controller_config":asdict(cfg),"started_unix":time.time(),
              "environment_config":None,"action_execution":"env.step only","physics_monitor_hz":200}
    (args.output/"protocol.json").write_text(json.dumps(manifest,indent=2)+"\n")
    env=MonitoredSO101Env();results=[]
    manifest["environment_config"]=env.cfg
    manifest["cube_rgba"]=env.model.geom_rgba[env.cube_geom_id].tolist()
    (args.output/"protocol.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (args.output/"episodes.jsonl").write_text("")
    try:
        for seed in manifest["seeds"]:
            result=ScriptedExpert(env,cfg,verbose=args.verbose).run(seed)
            results.append(result)
            with (args.output/"episodes.jsonl").open("a") as f:f.write(json.dumps(result)+"\n")
            print(json.dumps({k:result[k] for k in ["seed","success","failure_stage","failure","completion_time_s",
                                                   "grasp_lift_verified","dropped","max_cube_bottom_clearance_m",
                                                   "max_robot_penetration_m"]}),flush=True)
    finally:env.close()
    successes=[r for r in results if r["success"]]
    summary={"episodes":len(results),"true_successes":len(successes),
             "true_success_rate":len(successes)/len(results),
             "environment_successes":sum(r["environment_success"] for r in results),
             "verified_lifts":sum(r["grasp_lift_verified"] for r in results),
             "drops":sum(r["dropped"] for r in results),
             "numeric_failures":sum(r["numeric_failure"] for r in results),
             "severe_collisions":sum(r["max_robot_penetration_m"]>cfg.severe_penetration_m for r in results),
             "mean_success_time_s":float(np.mean([r["completion_time_s"] for r in successes])) if successes else None,
             "max_success_time_s":max((r["completion_time_s"] for r in successes),default=None),
             "stage_success_counts":{s:sum(r["stages"][s] for r in results) for s in STAGES},
             "failure_stages":dict(Counter(r["failure_stage"] for r in results if not r["success"])),
             "wall_seconds":time.time()-manifest["started_unix"]}
    stage_durations={s:[] for s in STAGES}
    for r in results:
        previous=0.
        for stage in r["stage_records"]:
            stage_durations[stage["stage"]].append(stage["time_s"]-previous)
            previous=stage["time_s"]
    summary["stage_mean_duration_s"]={s:float(np.mean(v)) if v else None for s,v in stage_durations.items()}
    summary["stage_success_rates"]={s:summary["stage_success_counts"][s]/len(results) for s in STAGES}
    summary["max_robot_penetration_m"]=max(r["max_robot_penetration_m"] for r in results)
    summary["max_cube_table_penetration_m"]=max(r["max_cube_table_penetration_m"] for r in results)
    summary["max_arm_joint_jump_rad"]=max(r["max_arm_joint_jump_rad"] for r in results)
    summary["max_gripper_jump_rad"]=max(r["max_gripper_jump_rad"] for r in results)
    summary["min_achieved_max_lift_m"]=min(r["max_cube_bottom_clearance_m"] for r in results)
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    fields=["seed","success","environment_success","grasp_lift_verified","dropped","numeric_failure",
            "failure_stage","failure","control_steps","completion_time_s","max_cube_bottom_clearance_m",
            "max_robot_penetration_m","max_planned_penetration_m","max_action_joint_jump_rad",
            "max_arm_joint_jump_rad","max_gripper_jump_rad","max_cube_table_penetration_m"]
    fields+=["stage_"+s for s in STAGES]
    with (args.output/"episodes.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in results:
            row={k:r.get(k) for k in fields}
            row.update({"stage_"+s:r["stages"][s] for s in STAGES})
            writer.writerow(row)
    print("SUMMARY",json.dumps(summary),flush=True)
if __name__=="__main__":main()
