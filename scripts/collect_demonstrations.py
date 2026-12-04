"""Collect strict-success trajectories with pre-step observation capture."""
from _rendering import configure_rendering
configure_rendering()
import argparse,csv,json,subprocess,time,sys,os
from pathlib import Path
from dataclasses import asdict
from importlib.metadata import version
from so101_sim2real.config import ROOT,JOINT_NAMES
from so101_sim2real.dataset import RecordingSO101Env,DemonstrationWriter
from so101_sim2real.expert import ScriptedExpert,ExpertConfig

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["pilot","formal"],required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((ROOT/"configs/p3_collection.json").read_text())
    cfg=ExpertConfig();env=RecordingSO101Env()
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    manifest={"schema":"so101-p3-v1","mode":args.mode,"protocol":protocol,
              "code_commit":commit,"code_note":"pilot working tree" if args.mode=="pilot" else "committed collection implementation",
              "environment_config":env.cfg,"expert_config":asdict(cfg),"joint_names":list(JOINT_NAMES),
              "action_low":env.action_space.low.astype(float).tolist(),"action_high":env.action_space.high.astype(float).tolist(),
              "cube_rgba":env.model.geom_rgba[env.cube_geom_id].tolist(),
              "renderer":{"backend":os.environ.get("MUJOCO_GL"),"device_id":os.environ.get("MUJOCO_EGL_DEVICE_ID")},
              "packages":{n:version(n) for n in ["mujoco","gymnasium","numpy","h5py"]},
              "hdf5_path":str(args.output.resolve()/"demonstrations.hdf5"),"started_unix":time.time(),
              "success_rule":"unchanged P2 strict physical and stage criteria",
              "action_source":"actual named-actuator data.ctrl read after env.step",
              "observation_alignment":"cached o_t verified before step, then a_t, then append o_(t+1)",
              "policy_observation_keys":["top_rgb","wrist_rgb","robot_state"],"diagnostics_are_policy_inputs":False}
    writer=DemonstrationWriter(args.output/"demonstrations.hdf5",manifest)
    attempts=[]
    splits=["pilot"] if args.mode=="pilot" else ["train","validation"]
    csv_fields=["attempt","split","seed","accepted","episode_id","control_steps","completion_time_s","failure_stage","failure"]
    try:
        with (args.output/"attempts.csv").open("w",newline="") as table, (args.output/"attempts.jsonl").open("w") as stream:
            csv_writer=csv.DictWriter(table,fieldnames=csv_fields);csv_writer.writeheader()
            for split in splits:
                accepted=0
                for seed in protocol[split]["primary_seeds"]+protocol[split]["reserve_seeds"]:
                    result=ScriptedExpert(env,cfg).run(seed)
                    entry=writer.append(env.trace,result,split,commit) if result["success"] else None
                    record={"attempt":len(attempts),"split":split,"seed":seed,"accepted":bool(result["success"]),
                            "episode_id":entry["episode_id"] if entry else "",
                            "control_steps":result["control_steps"],"completion_time_s":result["completion_time_s"],
                            "failure_stage":result["failure_stage"],"failure":result["failure"]}
                    csv_writer.writerow(record);table.flush()
                    stream.write(json.dumps({**record,"expert_result":result})+"\n");stream.flush()
                    attempts.append(record)
                    if entry:accepted+=1
                    if accepted==1 or accepted%20==0 or not entry:
                        print(f"{split}: accepted {accepted}/{protocol[split]['target']}, attempts {len(attempts)}, seed {seed}",flush=True)
                    if accepted==protocol[split]["target"]:break
                if accepted!=protocol[split]["target"]:raise RuntimeError(f"Exhausted predeclared {split} seeds")
    finally:
        env.close()
        manifest["episodes"]=writer.entries;manifest["attempts"]=attempts
        manifest["ended_unix"]=time.time();manifest["wall_seconds"]=manifest["ended_unix"]-manifest["started_unix"]
        manifest["total_actions"]=sum(e["actions"] for e in writer.entries)
        manifest["total_observations"]=sum(e["observations"] for e in writer.entries)
        manifest["split_counts"]={s:len(ids) for s,ids in writer.split_ids.items()}
        manifest["failed_attempts"]=sum(not a["accepted"] for a in attempts)
        writer.close(manifest)
        manifest["hdf5_size_bytes"]=(args.output/"demonstrations.hdf5").stat().st_size
        (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("COLLECTION_COMPLETE",json.dumps({k:manifest[k] for k in ["split_counts","total_actions","total_observations","failed_attempts","hdf5_size_bytes","wall_seconds"]}),flush=True)
if __name__=="__main__":main()
