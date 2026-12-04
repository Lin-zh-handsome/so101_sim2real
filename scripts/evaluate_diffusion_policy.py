"""Resumable fixed-seed evaluation; each native worker owns at most eight episodes."""
from _rendering import configure_rendering
configure_rendering()
from pathlib import Path
import argparse, json, os, subprocess, sys, time, csv, fcntl
from collections import deque
import numpy as np
import torch
from so101_sim2real.config import ROOT
from so101_sim2real.learning.policy import make_policy
from so101_sim2real.learning.data import observation_batch
from so101_sim2real.learning.evaluation import PolicyEvaluationEnv, PhysicalTaskMonitor

def worker_unlocked(checkpoint, output, seeds, chunk_index):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config, environment = state["config"], state["environment_config"]
    epoch = state["epoch"]
    policy = make_policy(config, state["normalization"])
    policy.load_state_dict(state["ema"])
    del state
    device = torch.device("cuda:0")
    policy.to(device).eval()
    torch.manual_seed(700000 + chunk_index)
    np.random.seed(700000 + chunk_index)
    envs, histories, traces, infos = [], [], [], []
    latencies = []
    done = [False] * len(seeds)
    try:
        for seed in seeds:
            env = PolicyEvaluationEnv(overrides=environment)
            obs, info = env.reset(seed=seed)
            env.physical_monitor = PhysicalTaskMonitor(env, config["evaluation"])
            envs.append(env)
            histories.append(deque([obs, obs], maxlen=2))
            infos.append(info)
            traces.append({"actions": [], "robot_state": [obs["robot_state"].copy()],
                           "cube_pose": [env.diagnostics()["cube_pose"].copy()],
                           "timestamp": [0.], "rewards": [], "terminated": [], "truncated": [],
                           "initial_cube_pose": env.diagnostics()["cube_pose"].tolist()})
        with torch.inference_mode():
            for block in range((config["evaluation"]["max_steps"] + 7) // 8):
                torch.cuda.synchronize()
                start = time.perf_counter()
                prediction = policy.predict_action(observation_batch(histories, device))
                actions = prediction["action"].cpu().numpy()
                torch.cuda.synchronize()
                latencies.append((time.perf_counter() - start) * 1000)
                if actions.shape != (len(seeds), 8, 6) or not np.isfinite(actions).all():
                    raise RuntimeError("Invalid policy action block")
                for offset in range(8):
                    for index, env in enumerate(envs):
                        if done[index]:
                            continue
                        obs, reward, terminated, truncated, info = env.step(actions[index, offset])
                        histories[index].append(obs)
                        infos[index] = info
                        trace = traces[index]
                        trace["actions"].append(env.data.ctrl[env.actuator_ids].copy())
                        trace["robot_state"].append(obs["robot_state"].copy())
                        trace["cube_pose"].append(env.diagnostics()["cube_pose"].copy())
                        trace["timestamp"].append(info["sim_time"])
                        trace["rewards"].append(reward)
                        trace["terminated"].append(terminated)
                        trace["truncated"].append(truncated)
                        done[index] = bool(terminated or truncated or env.physical_monitor.numeric_failure)
                    if all(done):
                        break
                if all(done):
                    break
        rows = []
        trace_dir = output / "traces"
        trace_dir.mkdir(exist_ok=True)
        for seed, env, trace, info in zip(seeds, envs, traces, infos):
            metrics = env.physical_monitor.summary(info["is_success"])
            path = trace_dir / f"seed_{seed}.npz"
            np.savez_compressed(path, **{key: np.asarray(value) for key, value in trace.items()})
            if metrics["strict_success"]:
                failure = ""
            elif metrics["numeric_failure"]:
                failure = "numerical_failure"
            elif metrics["severe_collision"]:
                failure = "severe_collision"
            elif not metrics["grasped"]:
                failure = "no_verified_grasp"
            elif not metrics["lifted"]:
                failure = "no_verified_lift"
            elif metrics["dropped"]:
                failure = "unintended_drop"
            elif not metrics["environment_success"]:
                failure = "place_release_or_stability_failed"
            else:
                failure = "strict_physics_criteria_failed"
            rows.append({"epoch": epoch, "seed": seed, **metrics,
                         "control_steps": len(trace["actions"]), "episode_time_s": info["sim_time"],
                         "task_completion_time_s": info["sim_time"] if metrics["strict_success"] else None,
                         "total_reward": float(sum(trace["rewards"])), "failure": failure,
                         "trace_file": str(path)})
        result = {"epoch": epoch, "seeds": seeds, "results": rows, "inference_latency_ms": latencies,
                  "peak_cuda_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "sampling_seed": 700000 + chunk_index}
        temp = output / f"chunk_{chunk_index:02d}.tmp.json"
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(output / f"chunk_{chunk_index:02d}.json")
        print("EVAL_CHUNK_COMPLETE", epoch, chunk_index, sum(row["strict_success"] for row in rows), len(rows), flush=True)
    finally:
        for env in envs:
            env.close()

def worker(checkpoint, output, seeds, chunk_index):
    with (output/f"chunk_{chunk_index:02d}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (output/f"chunk_{chunk_index:02d}.json").exists():
            return
        return worker_unlocked(checkpoint,output,seeds,chunk_index)

def evaluate(checkpoint, output):
    output.mkdir(parents=True, exist_ok=True)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config, epoch = state["config"], state["epoch"]
    del state
    seeds = config["evaluation"]["seeds"]
    size = config["evaluation"]["batch_environments"]
    chunks = [seeds[i:i+size] for i in range(0, len(seeds), size)]
    for index, chunk in enumerate(chunks):
        result_path = output / f"chunk_{index:02d}.json"
        if result_path.exists():
            continue
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--checkpoint", str(checkpoint),
                   "--output", str(output), "--worker-seeds", ",".join(map(str, chunk)),
                   "--chunk-index", str(index)]
        for attempt in range(3):
            with (output / f"chunk_{index:02d}_attempt_{attempt}.log").open("w") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode == 0:
                break
            if result.returncode not in (-11, -6) or attempt == 2:
                raise RuntimeError(f"Evaluation worker failed: chunk {index}, code {result.returncode}")
        print("EVAL_PROGRESS", epoch, index+1, len(chunks), flush=True)
    data = [json.loads((output / f"chunk_{index:02d}.json").read_text()) for index in range(len(chunks))]
    rows = [row for chunk in data for row in chunk["results"]]
    latencies = np.concatenate([chunk["inference_latency_ms"] for chunk in data])
    successful_times = [row["task_completion_time_s"] for row in rows if row["strict_success"]]
    summary = {"epoch": epoch, "episodes": len(rows),
               **{key+"_rate": float(np.mean([row[key] for row in rows]))
                  for key in ("strict_success", "environment_success", "grasped", "lifted")},
               "strict_successes": sum(row["strict_success"] for row in rows),
               "dropped_episodes": sum(row["dropped"] for row in rows),
               "numeric_failures": sum(row["numeric_failure"] for row in rows),
               "severe_collisions": sum(row["severe_collision"] for row in rows),
               "mean_successful_task_time_s": float(np.mean(successful_times)) if successful_times else None,
               "mean_episode_time_s": float(np.mean([row["episode_time_s"] for row in rows])),
               "inference_batch_latency_ms": {"mean": float(latencies.mean()),
                   "p50": float(np.percentile(latencies,50)), "p95": float(np.percentile(latencies,95)),
                   "batches": len(latencies), "batch_environments": size},
               "peak_cuda_memory_allocated_bytes": max(chunk["peak_cuda_memory_allocated_bytes"] for chunk in data),
               "checkpoint": str(checkpoint), "seeds": seeds}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("EVALUATION_COMPLETE", json.dumps(summary), flush=True)
    return summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-seeds")
    parser.add_argument("--chunk-index", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker_seeds:
        worker(args.checkpoint, args.output, list(map(int, args.worker_seeds.split(","))), args.chunk_index)
    else:
        with (args.output/"evaluation.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (args.output/"summary.json").exists():
                evaluate(args.checkpoint,args.output)

if __name__ == "__main__":
    main()
