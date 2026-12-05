"""USB adapter for the shared saved-action replay implementation."""
from _rendering import configure_rendering
configure_rendering()
import argparse,json
from pathlib import Path
import numpy as np
from so101_sim2real.dataset import HDF5Demonstrations,replay_transition_sequence
from so101_sim2real.usb_env import SO101USBInsertionEnv

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",type=Path);parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--all",action="store_true")
    args=parser.parse_args()
    with HDF5Demonstrations(args.dataset) as reader:
        manifest=reader.manifest
        if args.all:ids=reader.episode_ids()
        else:
            selection=manifest["protocol"]["replay_selection"]
            rng=np.random.default_rng(selection["rng_seed"]);ids=[]
            for split in ["train","validation"]:
                ids.extend(rng.choice(reader.episode_ids(split),size=selection[split],replace=False).tolist())
        env=SO101USBInsertionEnv(overrides=manifest["environment_config"])
        def success(environment,info):
            return (info["is_success"] and info["valid_insertion"] and not info["grasp_lost"]
                and not info["numeric_failure"] and info["bilateral_grasp"])
        try:
            rows=[replay_transition_sequence(reader,id,env,pose_key="plug_pose",strict_success=success) for id in ids]
        finally:env.close()
    report={"passed":all(x["success"] and x["consistent"] for x in rows),
        "selection":"all pilot episodes" if args.all else "fixed RNG104000;9 train+1 validation",
        "episodes":len(rows),"successes":sum(x["success"] for x in rows),
        "consistent_trajectories":sum(x["consistent"] for x in rows),"results":rows}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
    if not report["passed"]:raise SystemExit(1)

if __name__=="__main__":main()
