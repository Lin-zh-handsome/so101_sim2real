"""Collect short native-process shards and assemble a complete 180/20 HDF5."""
import argparse,csv,json,os,subprocess,time,concurrent.futures
from pathlib import Path
import h5py
import numpy as np
from _rendering import configure_rendering
from so101_sim2real.config import ROOT
from so101_sim2real.dataset import DemonstrationWriter

def episode_entry(group,new_id,source_file,source_id):
    if "plug_pose" in group["diagnostics"]:
        entry=json.loads(group.attrs["entry_json"])
        entry.update(episode_id=new_id,source_hdf5=str(source_file),source_episode_id=source_id,
            source_commit=str(group.attrs["source_commit"]))
        return entry
    pose=group["diagnostics/cube_pose"][0];w,x,y,z=pose[3:]
    t=len(group["actions"])
    return {"episode_id":new_id,"seed":int(group.attrs["seed"]),"split":str(group.attrs["split"]),
            "actions":t,"observations":t+1,"duration_s":float(group["observations/timestamp"][-1]),
            "strict_success":bool(group.attrs["strict_success"]),"initial_cube_pose":pose.tolist(),
            "initial_yaw_rad":float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))),
            "pre_step_checks":int(group.attrs["pre_step_checks"]),
            "actual_control_checks":int(group.attrs["actual_control_checks"]),
            "source_commit":str(group.attrs["source_commit"]),
            "source_hdf5":str(source_file),"source_episode_id":source_id}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--task",choices=["pickplace","usb"],default="pickplace")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--recover-partial",type=Path)
    parser.add_argument("--config",type=Path,help="Environment YAML propagated to every collection worker")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--episodes-per-worker",type=int,default=20)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    started_unix=time.time()
    configure_rendering()
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONFAULTHANDLER="1")
    protocol=json.loads((ROOT/("configs/usb_collection.json" if args.task=="usb" else "configs/p3_collection.json")).read_text())
    complete={"train":[],"validation":[]};sources=[];attempts=[];events=[]
    if args.recover_partial:
        partial=args.recover_partial/"demonstrations.hdf5"
        with h5py.File(partial,"r") as f:
            for key in f["episodes"]:
                g=f["episodes"][key]
                if bool(g.attrs.get("strict_success",False)):
                    complete[str(g.attrs["split"])].append(int(g.attrs["seed"]))
        sources.append(partial)
        attempts.extend(csv.DictReader((args.recover_partial/"attempts.csv").open()))
        interruption=args.recover_partial/"native_interruption.json"
        events.append(json.loads(interruption.read_text()) if interruption.exists() else {"status":"interrupted source"})
        print("Recovering flushed strict-success episodes:",sum(map(len,complete.values())),flush=True)
    jobs=[]
    for split in ("train","validation"):
        cfg=protocol[split];existing=set(complete[split]);remaining=cfg["target"]-len(existing)
        primary=[s for s in cfg["primary_seeds"] if s not in existing]
        if remaining<0:raise RuntimeError("Partial data exceeds requested split")
        chunks=[primary[k:k+args.episodes_per_worker] for k in range(0,len(primary),args.episodes_per_worker)]
        if not chunks and remaining:chunks=[[]]
        reserve_chunks=np.array_split(np.asarray(cfg["reserve_seeds"],dtype=int),len(chunks)) if chunks else []
        for chunk,reserve in zip(chunks,reserve_chunks):
            target=min(len(chunk) if chunk else remaining,remaining);remaining-=target
            if target<=0:continue
            job={"split":split,"target":target,"primary_seeds":chunk,"reserve_seeds":reserve.tolist()}
            directory=args.output/"shards"/f"worker_{len(jobs):02d}_{split}"
            directory.mkdir(parents=True,exist_ok=True)
            plan=directory/"worker_plan.json";plan.write_text(json.dumps(job,indent=2)+"\n")
            jobs.append((directory,plan))
        if remaining:raise RuntimeError("Not enough planned primary seeds for missing episodes")
    def execute(job):
        directory,plan=job
        command=[str(ROOT/".venv/bin/python"),"-X","faulthandler","scripts/collect_usb_demonstrations.py" if args.task=="usb" else "scripts/collect_demonstrations.py",
                 "--mode","worker","--worker-plan",str(plan.resolve()),"--output",str(directory.resolve())]
        if args.config:command.extend(["--config",str(args.config.resolve())])
        with (directory/"run.log").open("w") as log:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        return directory,result.returncode
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for directory,code in pool.map(execute,jobs):
            print("Worker completed",directory.name,"code",code,flush=True)
            if code:raise RuntimeError(f"Worker failure {directory}; inspect run.log and attempt_events.jsonl")
    for directory,plan in jobs:
        sources.append(directory/"demonstrations.hdf5")
        attempts.extend(csv.DictReader((directory/"attempts.csv").open()))
    if not sources:raise RuntimeError("No data sources")
    with h5py.File(sources[0],"r") as f:manifest=json.loads(f.attrs["manifest_json"])
    manifest.update(mode="formal",protocol=protocol,assembly_code_commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),native_process_events=events,
        started_unix=started_unix,
        execution={"episodes_per_worker":args.episodes_per_worker,"parallel_workers":args.workers,
                   "renderer_device_id":env.get("MUJOCO_EGL_DEVICE_ID"),"shard_count":len(jobs)})
    manifest["hdf5_path"]=str((args.output/"demonstrations.hdf5").resolve())
    writer=DemonstrationWriter(args.output/"demonstrations.hdf5",manifest)
    seen=set()
    try:
        for source in sources:
            with h5py.File(source,"r") as f:
                for source_id in f["episodes"]:
                    group=f["episodes"][source_id];seed=int(group.attrs["seed"])
                    if seed in seen:raise RuntimeError("Duplicate accepted seed")
                    if not bool(group.attrs["strict_success"]):raise RuntimeError("Rejected trajectory in source")
                    seen.add(seed)
                    new_id=f"episode_{len(writer.entries):06d}"
                    f.copy(group,writer.episodes,name=new_id)
                    entry=episode_entry(group,new_id,source,source_id)
                    if "plug_pose" in group["diagnostics"]:
                        writer.episodes[new_id].attrs["entry_json"]=json.dumps(entry)
                    writer.entries.append(entry);writer.split_ids.setdefault(entry["split"],[]).append(new_id)
                writer.file.flush()
        counts={split:len(ids) for split,ids in writer.split_ids.items()}
        if counts!={"train":180,"validation":20}:raise RuntimeError(f"Incorrect final counts {counts}")
        lookup={str(e["seed"]):e["episode_id"] for e in writer.entries}
        for index,a in enumerate(attempts):
            a["attempt"]=index
            if str(a["accepted"]).lower()=="true":a["episode_id"]=lookup[str(a["seed"])]
        manifest["first_collection_code_commit"]=manifest["code_commit"]
        manifest["code_commit"]=manifest["assembly_code_commit"]
        manifest.update(episodes=writer.entries,split_counts=counts,total_actions=sum(e["actions"] for e in writer.entries),
                        total_observations=sum(e["observations"] for e in writer.entries),
                        collection_code_commits=sorted(set(e["source_commit"] for e in writer.entries)),
                        attempts=attempts,failed_attempts=sum(str(a["accepted"]).lower()!="true" for a in attempts),
                        technical_interruptions=len(events),ended_unix=time.time())
        manifest["wall_seconds"]=manifest["ended_unix"]-started_unix
    finally:writer.close(manifest)
    manifest["hdf5_size_bytes"]=(args.output/"demonstrations.hdf5").stat().st_size
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    fields=["attempt","split","seed","accepted","episode_id","control_steps","completion_time_s","failure_stage","failure"]
    accepted_lookup={str(e["seed"]):e["episode_id"] for e in manifest["episodes"]}
    with (args.output/"attempts.csv").open("w",newline="") as stream:
        csv_writer=csv.DictWriter(stream,fieldnames=fields);csv_writer.writeheader()
        for index,a in enumerate(attempts):
            a=dict(a);a["attempt"]=index
            if str(a["accepted"]).lower()=="true":a["episode_id"]=accepted_lookup[str(a["seed"])]
            csv_writer.writerow(a)
    print("BATCH_COLLECTION_COMPLETE",json.dumps({k:manifest[k] for k in
        ["split_counts","total_actions","total_observations","failed_attempts","technical_interruptions","hdf5_size_bytes"]}),flush=True)
if __name__=="__main__":main()
