"""Validate a wider initial-position distribution with real complete expert episodes."""
from _rendering import configure_rendering
configure_rendering()
from pathlib import Path
import argparse, concurrent.futures, csv, json, os, subprocess, sys, time
from collections import Counter
import numpy as np
import mujoco
import yaml
from so101_sim2real.config import ROOT
from so101_sim2real.expert import MonitoredSO101Env, ScriptedExpert, ExpertConfig
from so101_sim2real.learning.evaluation import PhysicalTaskMonitor

class WorkspaceEnv(MonitoredSO101Env):
    independent_monitor=None
    forced_options=None
    segmentation_renderer=None
    def __init__(self, config_path):
        super().__init__(config_path=config_path)
        self.metric_config=yaml.safe_load((ROOT/"configs/p4_cnn_dp.yaml").read_text())["evaluation"]
    def _success_metrics(self):
        metrics=super()._success_metrics()
        if self.independent_monitor is not None:
            self.independent_monitor.observe(metrics)
        return metrics
    def reset(self, *, seed=None, options=None):
        self.independent_monitor=None
        obs,info=super().reset(seed=seed,options=options or self.forced_options)
        self.initial_visibility={}
        if self.segmentation_renderer is None:
            self.segmentation_renderer=mujoco.Renderer(self.model,height=128,width=128)
            self.segmentation_renderer.enable_segmentation_rendering()
        for name,camera in [("top","top_cam"),("wrist","wrist_cam")]:
            self.segmentation_renderer.update_scene(self.data,camera=camera)
            segmentation=self.segmentation_renderer.render()
            mask=(segmentation[:,:,0]==self.cube_geom_id)&(segmentation[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
            self.initial_visibility[name+"_cube_pixels"]=int(mask.sum())
        self.independent_monitor=PhysicalTaskMonitor(self,self.metric_config)
        return obs,info
    def close(self):
        if self.segmentation_renderer is not None:
            self.segmentation_renderer.close();self.segmentation_renderer=None
        super().close()

def run_worker(config, jobs, output):
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    env=WorkspaceEnv(config)
    expert_config=ExpertConfig()
    try:
        with (output/"episodes.jsonl").open("w") as stream:
            for job in jobs:
                env.forced_options={key:job[key] for key in ["cube_xy","cube_yaw"] if key in job} or None
                result=ScriptedExpert(env,expert_config).run(job["seed"])
                physical=env.independent_monitor.summary(result["environment_success"])
                row={"case":job,**result,"phase_free":physical,**env.initial_visibility}
                row["accepted"]=bool(result["success"] and physical["strict_success"])
                rows.append(row)
                stream.write(json.dumps(row)+"\n");stream.flush()
                if not row["accepted"]:
                    print("WORKSPACE_CASE_FAILED",job,result["failure"],flush=True)
    finally:
        env.close()
    (output/"worker_results.json").write_text(json.dumps(rows,indent=2)+"\n")
    print("WORKSPACE_WORKER_COMPLETE",len(rows),sum(row["accepted"] for row in rows),flush=True)

def run(config, protocol, output, workers):
    output.mkdir(parents=True,exist_ok=True)
    jobs=json.loads(protocol.read_text())["episodes"]
    chunks=[jobs[i:i+15] for i in range(0,len(jobs),15)]
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONFAULTHANDLER="1")
    started=time.time()
    def execute(item):
        index,chunk=item
        directory=output/"shards"/f"worker_{index:02d}";directory.mkdir(parents=True,exist_ok=True)
        plan=directory/"plan.json";plan.write_text(json.dumps(chunk,indent=2)+"\n")
        command=[sys.executable,"-u",str(Path(__file__).resolve()),"--config",str(config.resolve()),
                 "--worker-plan",str(plan),"--output",str(directory)]
        with (directory/"run.log").open("w") as log:
            code=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if code:raise RuntimeError(f"Workspace worker failed: {directory}, code{code}")
        return json.loads((directory/"worker_results.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(execute,enumerate(chunks)))
    rows=[row for chunk in results for row in chunk]
    (output/"episodes.json").write_text(json.dumps(rows,indent=2)+"\n")
    success=[row for row in rows if row["accepted"]]
    summary={"episodes":len(rows),"full_task_successes":len(success),
        "full_task_success_rate":len(success)/len(rows),
        "phase_free_successes":sum(row["phase_free"]["strict_success"] for row in rows),
        "numeric_failures":sum(row["numeric_failure"] or row["phase_free"]["numeric_failure"] for row in rows),
        "severe_collisions":sum(row["phase_free"]["severe_collision"] for row in rows),
        "drops":sum(row["phase_free"]["dropped"] for row in rows),
        "mean_success_time_s":float(np.mean([row["completion_time_s"] for row in success])) if success else None,
        "max_success_time_s":max([row["completion_time_s"] for row in success],default=None),
        "initial_top_visible_cases":sum(row["top_cube_pixels"]>=4 for row in rows),
        "initial_wrist_visible_cases":sum(row["wrist_cube_pixels"]>=4 for row in rows),
        "initial_visible_in_either_camera":sum(max(row["top_cube_pixels"],row["wrist_cube_pixels"])>=4 for row in rows),
        "failure_stages":dict(Counter(row["failure_stage"] for row in rows if not row["accepted"])),
        "max_robot_penetration_m":max(row["phase_free"]["max_robot_penetration_m"] for row in rows),
        "max_cube_table_penetration_m":max(row["phase_free"]["max_cube_table_penetration_m"] for row in rows),
        "wall_seconds":time.time()-started,"environment_config":yaml.safe_load(config.read_text()),
        "source_protocol":str(protocol),"physical_gpu_index":os.environ.get("MUJOCO_EGL_DEVICE_ID"),
        "parallel_workers":workers,"episodes_per_native_process":15}
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    fields=["seed","kind","requested_x_m","requested_y_m","requested_yaw_rad",
            "initial_x_m","initial_y_m","initial_yaw_rad","accepted","expert_success","phase_free_success",
            "completion_time_s","failure_stage","failure","grasp_lift_verified","dropped",
            "numeric_failure","severe_collision","max_robot_penetration_m","max_cube_table_penetration_m",
            "top_cube_pixels","wrist_cube_pixels"]
    with (output/"episodes.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:
            q=row["initial_cube_pose"][3:];w,x,y,z=q
            writer.writerow({"seed":row["seed"],"kind":row["case"].get("kind","random"),
                "requested_x_m":row["case"].get("cube_xy",[None,None])[0],
                "requested_y_m":row["case"].get("cube_xy",[None,None])[1],
                "requested_yaw_rad":row["case"].get("cube_yaw"),
                "initial_x_m":row["initial_cube_pose"][0],"initial_y_m":row["initial_cube_pose"][1],
                "initial_yaw_rad":float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))),
                "accepted":row["accepted"],"expert_success":row["success"],
                "phase_free_success":row["phase_free"]["strict_success"],
                "completion_time_s":row["completion_time_s"],"failure_stage":row["failure_stage"],
                "failure":row["failure"],"grasp_lift_verified":row["grasp_lift_verified"],
                "dropped":row["phase_free"]["dropped"],"numeric_failure":row["phase_free"]["numeric_failure"],
                "severe_collision":row["phase_free"]["severe_collision"],
                "max_robot_penetration_m":row["phase_free"]["max_robot_penetration_m"],
                "max_cube_table_penetration_m":row["phase_free"]["max_cube_table_penetration_m"],
                "top_cube_pixels":row["top_cube_pixels"],"wrist_cube_pixels":row["wrist_cube_pixels"]})
    print("WORKSPACE_VALIDATION_COMPLETE",json.dumps({k:v for k,v in summary.items() if k!="environment_config"}),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--protocol",type=Path)
    parser.add_argument("--worker-plan",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    if args.worker_plan:
        run_worker(args.config,json.loads(args.worker_plan.read_text()),args.output)
    else:
        run(args.config,args.protocol,args.output,args.workers)

if __name__=="__main__":
    main()
