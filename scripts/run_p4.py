"""Run P4 to completion on one GPU, recovering native crashes and publishing results."""
from pathlib import Path
import argparse, fcntl, json, os, subprocess, sys, threading, time

ROOT=Path(__file__).resolve().parents[1]

def main():
    import yaml
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=ROOT/"configs/p4_cnn_dp.yaml")
    args=parser.parse_args()
    config=yaml.safe_load(args.config.read_text())
    output=ROOT/config["output"]
    output.mkdir(parents=True,exist_ok=True)
    with (output/"pipeline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stop=threading.Event()
        gpu=os.environ["CUDA_VISIBLE_DEVICES"]
        def sample_resources():
            result=subprocess.run(["nvidia-smi","-i",gpu,
                "--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits"],capture_output=True,text=True)
            row={"time_unix":time.time(),"gpu":gpu,"measurement":result.stdout.strip()}
            with (output/"resource_samples.jsonl").open("a") as stream:
                stream.write(json.dumps(row)+"\n")
        def hourly_resources():
            sample_resources()
            while not stop.wait(3600):
                sample_resources()
                print("HOURLY_RESOURCE_SAMPLE_SAVED",flush=True)
        thread=threading.Thread(target=hourly_resources,daemon=True)
        thread.start()
        started=time.time()
        (output/"pipeline_start.json").write_text(json.dumps({"started_unix":started,
            "gpu":gpu,"pid":os.getpid(),"config":str(args.config)},indent=2)+"\n")
        try:
            for attempt in range(3):
                command=[sys.executable,"-u",str(ROOT/"scripts/train_diffusion_policy.py"),
                         "--config",str(args.config)]
                process=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,text=True,bufsize=1)
                print("TRAIN_PROCESS_STARTED",process.pid,"attempt",attempt,flush=True)
                with (output/"train.log").open("a") as log:
                    for line in process.stdout:
                        log.write(line);log.flush()
                        if line.startswith(("TRAINING_STARTED","TRAINING_RESUMED","FIRST_VALID_BATCH",
                                            "EVALUATION_STARTED","EVALUATION_FINISHED",
                                            "P4_TRAINING_AND_EVALUATION_COMPLETE")):
                            print(line.rstrip(),flush=True)
                code=process.wait()
                if code==0:
                    break
                print("TRAIN_PROCESS_FAILED",code,(output/"train.log").read_text()[-2500:],flush=True)
                if code not in (-11,-6) or attempt==2:
                    raise RuntimeError(f"Training process failed with code {code}")
                time.sleep(5)
            subprocess.run([sys.executable,"-u",str(ROOT/"scripts/finalize_p4.py"),
                            "--config",str(args.config),"--publish"],cwd=ROOT,check=True)
            (output/"pipeline_complete.json").write_text(json.dumps(
                {"started_unix":started,"ended_unix":time.time(),"wall_s":time.time()-started},indent=2)+"\n")
            print("P4_PIPELINE_COMPLETE",flush=True)
        finally:
            stop.set()
            sample_resources()

if __name__=="__main__":
    main()
