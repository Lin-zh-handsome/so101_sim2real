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

def main(task="pickplace"):
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["pilot","formal","worker"],required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--worker-plan",type=Path)
    parser.add_argument("--config",type=Path,help="Environment YAML, including the selected lighting profile")
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((ROOT/("configs/usb_collection.json" if task=="usb" else "configs/p3_collection.json")).read_text())
    if task=="usb":
        from so101_sim2real.usb_dataset import RecordingUSBEnv,usb_entry_metadata
        from so101_sim2real.usb_expert import USBInsertionExpert
        cfg=None
        env=RecordingUSBEnv(config_path=args.config or ROOT/"configs/usb_dataset_v1.yaml")
        def run_expert(seed):
            expert=USBInsertionExpert(env);env.phase_provider=lambda:getattr(expert,"phase","reset")
            try:
                result=expert.run(seed);result["control_steps"]=result["steps"]
                return result
            except Exception as exc:
                return {"seed":seed,"success":False,"control_steps":0,"completion_time_s":float(env.data.time),
                    "failure_stage":"reset","failure":repr(exc)}
    else:
        cfg=ExpertConfig();env=RecordingSO101Env(config_path=args.config)
        def run_expert(seed):return ScriptedExpert(env,cfg).run(seed)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    manifest={"schema":"so101-usb-p3-v1" if task=="usb" else "so101-p3-v1","task":task,"mode":args.mode,"protocol":protocol,
              "code_commit":commit,"code_note":"pilot working tree" if args.mode=="pilot" else "committed collection implementation",
              "environment_config":env.cfg,"environment_config_path":str((args.config or ROOT/("configs/usb_dataset_v1.yaml" if task=="usb" else "configs/p1.yaml")).resolve()),
              "expert_config":asdict(cfg) if cfg is not None else {"class":"USBInsertionExpert","control_law":"unchanged accepted expert"},"joint_names":list(JOINT_NAMES),
              "action_low":env.action_space.low.astype(float).tolist(),"action_high":env.action_space.high.astype(float).tolist(),
              
              "renderer":{"backend":os.environ.get("MUJOCO_GL"),"device_id":os.environ.get("MUJOCO_EGL_DEVICE_ID")},
              "packages":{n:version(n) for n in ["mujoco","gymnasium","numpy","h5py"]},
              "hdf5_path":str(args.output.resolve()/"demonstrations.hdf5"),"started_unix":time.time(),
              "success_rule":"USB strict geometry, physical grasp and stage criteria" if task=="usb" else "unchanged P2 strict physical and stage criteria",
              "action_source":"actual named-actuator data.ctrl read after env.step",
              "observation_alignment":"cached o_t verified before step, then a_t, then append o_(t+1)",
              "policy_observation_keys":["top_rgb","wrist_rgb","robot_state"],"diagnostics_are_policy_inputs":False}
    if task=="usb":
        manifest["camera_freeze"]=json.loads((ROOT/"configs/usb_camera_freeze.json").read_text())
        manifest["usb_assets"]=json.loads((ROOT/"assets/usb_a/UPSTREAM.json").read_text())
    else:manifest["cube_rgba"]=env.model.geom_rgba[env.cube_geom_id].tolist()
    writer=DemonstrationWriter(args.output/"demonstrations.hdf5",manifest,
        entry_metadata=usb_entry_metadata if task=="usb" else None)
    attempts=[]
    worker_plan=json.loads(args.worker_plan.read_text()) if args.mode=="worker" else None
    splits=[worker_plan["split"]] if worker_plan else (["pilot"] if args.mode=="pilot" else ["train","validation"])
    if worker_plan:manifest["worker_plan"]=worker_plan
    events=(args.output/"attempt_events.jsonl").open("w")
    csv_fields=["attempt","split","seed","accepted","episode_id","control_steps","completion_time_s","failure_stage","failure"]
    try:
        with (args.output/"attempts.csv").open("w",newline="") as table, (args.output/"attempts.jsonl").open("w") as stream:
            csv_writer=csv.DictWriter(table,fieldnames=csv_fields);csv_writer.writeheader()
            for split in splits:
                accepted=0
                split_plan=worker_plan if worker_plan else protocol[split]
                for seed in split_plan["primary_seeds"]+split_plan["reserve_seeds"]:
                    events.write(json.dumps({"event":"attempt_started","seed":seed,"split":split,"time":time.time()})+"\n");events.flush()
                    result=run_expert(seed)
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
                        print(f"{split}: accepted {accepted}/{split_plan['target']}, attempts {len(attempts)}, seed {seed}",flush=True)
                    events.write(json.dumps({"event":"attempt_completed","seed":seed,"success":bool(entry),"time":time.time()})+"\n");events.flush()
                    if accepted==split_plan["target"]:break
                if accepted!=split_plan["target"]:raise RuntimeError(f"Exhausted predeclared {split} seeds")
    finally:
        events.close()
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
