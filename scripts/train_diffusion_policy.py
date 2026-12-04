"""Train the official CNN diffusion baseline with complete epoch-boundary recovery."""
from pathlib import Path
import argparse, copy, csv, json, math, os, random, subprocess, sys, time
from importlib.metadata import version
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from so101_sim2real.config import ROOT
from so101_sim2real.learning.data import prepare_cache, EpisodeWindows, prepare_batch
from so101_sim2real.learning.policy import make_policy, fit_normalization, make_ema

def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def worker_init(worker_id):
    torch.set_num_threads(1)

def save_checkpoint(path, epoch, global_step, config, environment, normalization,
                    policy, averaged, ema, optimizer, scheduler):
    state = {"epoch": epoch, "global_step": global_step, "config": config,
             "environment_config": environment, "normalization": normalization,
             "model": policy.state_dict(), "ema": averaged.state_dict(),
             "optimizer": optimizer.state_dict(), "lr_scheduler": scheduler.state_dict(),
             "ema_optimization_step": ema.optimization_step,
             "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                     "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}}
    temp = path.with_suffix(".tmp.pt")
    torch.save(state, temp)
    temp.replace(path)

def train(config_path):
    config = yaml.safe_load(config_path.read_text())
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    preflight = json.loads((output / "preflight.json").read_text())
    if not preflight["passed"]:
        raise RuntimeError("Required preflight checks have not passed")
    training = config["training"]
    torch.set_num_threads(training["torch_threads"])
    torch.backends.cuda.matmul.allow_tf32 = training["allow_tf32"]
    torch.backends.cudnn.allow_tf32 = training["allow_tf32"]
    torch.backends.cudnn.benchmark = True
    seed_all(config["seed"])
    index = prepare_cache(ROOT / config["dataset"], output / "cache")
    dataset = EpisodeWindows(output / "cache", "train")
    validation = EpisodeWindows(output / "cache", "validation")
    normalization = fit_normalization(dataset)
    atomic_json(output / "normalization_train_only.json", normalization)
    generator = torch.Generator()
    loader = DataLoader(dataset, batch_size=training["batch_size"], shuffle=True,
                        num_workers=training["num_workers"], pin_memory=True,
                        persistent_workers=True, worker_init_fn=worker_init, generator=generator)
    val_loader = DataLoader(validation, batch_size=training["batch_size"], shuffle=False,
                            num_workers=training["num_workers"], pin_memory=True,
                            persistent_workers=True, worker_init_fn=worker_init)
    device = torch.device("cuda:0")
    policy = make_policy(config, normalization).to(device)
    averaged = copy.deepcopy(policy).to(device)
    ema = make_ema(averaged)
    optimizer = torch.optim.AdamW(
        [param for param in policy.parameters() if param.requires_grad],
        lr=training["learning_rate"], betas=tuple(training["betas"]),
        eps=1e-8, weight_decay=training["weight_decay"])
    total_steps = len(loader) * training["epochs"]
    def lr_factor(step):
        warmup = training["warmup_steps"]
        if step < warmup:
            return step / max(1, warmup)
        progress = (step-warmup) / max(1, total_steps-warmup)
        return .5 * (1 + math.cos(math.pi * min(progress, 1.)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    last = checkpoint_dir / "last.pt"
    first_epoch, global_step = 1, 0
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        policy.load_state_dict(state["model"]); averaged.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["lr_scheduler"])
        ema.optimization_step = state["ema_optimization_step"]
        first_epoch, global_step = state["epoch"]+1, state["global_step"]
        random.setstate(state["rng"]["python"]); np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"].cpu())
        torch.cuda.set_rng_state_all([value.cpu() for value in state["rng"]["cuda"]])
        del state
        print("TRAINING_RESUMED", first_epoch, global_step, flush=True)
    metric_path = output / "losses.jsonl"
    if metric_path.exists():
        previous = [json.loads(line) for line in metric_path.read_text().splitlines() if line]
        previous = [row for row in previous if row["epoch"] < first_epoch]
        metric_path.write_text("".join(json.dumps(row)+"\n" for row in previous))
    metadata = {"config": config, "dataset": str(ROOT/config["dataset"]),
                "dataset_code_commit": index["manifest"]["code_commit"],
                "environment_config": index["manifest"]["environment_config"],
                "normalization_fit_episodes": len(dataset.entries),
                "train_windows": len(dataset), "validation_windows": len(validation),
                "batches_per_epoch": len(loader), "total_optimizer_steps": total_steps,
                "parameter_count": sum(param.numel() for param in policy.parameters()),
                "trainable_parameter_count": sum(param.numel() for param in policy.parameters() if param.requires_grad),
                "vision_parameter_count": sum(param.numel() for param in policy.obs_encoder.parameters()),
                "unet_parameter_count": sum(param.numel() for param in policy.model.parameters()),
                "device": torch.cuda.get_device_name(0),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "packages": {name: version(name) for name in ["torch","torchvision","diffusers","mujoco","numpy"]},
                "source_commit": subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()}
    atomic_json(output / "run_metadata.json", metadata)
    pending = [epoch for epoch in config["evaluation"]["epochs"]
               if (checkpoint_dir/f"epoch_{epoch:03d}.pt").exists()
               and not (output/"evaluation"/f"epoch_{epoch:03d}"/"summary.json").exists()]
    active, active_epoch, active_log = None, None, None
    def advance_evaluations(wait=False):
        nonlocal active, active_epoch, active_log
        if active is not None:
            code = active.wait() if wait else active.poll()
            if code is None:
                return
            active_log.close()
            if code:
                raise RuntimeError(f"Evaluation epoch {active_epoch} failed with code {code}")
            summary = json.loads((output/"evaluation"/f"epoch_{active_epoch:03d}"/"summary.json").read_text())
            print("EVALUATION_FINISHED", active_epoch, summary["strict_successes"], summary["episodes"], flush=True)
            active, active_epoch, active_log = None, None, None
        if active is None and pending:
            active_epoch = pending.pop(0)
            eval_dir = output/"evaluation"/f"epoch_{active_epoch:03d}"
            eval_dir.mkdir(parents=True, exist_ok=True)
            active_log = (eval_dir/"manager.log").open("a")
            command = [sys.executable,"-u",str(ROOT/"scripts/evaluate_diffusion_policy.py"),
                       "--checkpoint",str(checkpoint_dir/f"epoch_{active_epoch:03d}.pt"),
                       "--output",str(eval_dir)]
            active = subprocess.Popen(command,cwd=ROOT,stdout=active_log,stderr=subprocess.STDOUT)
            print("EVALUATION_STARTED",active_epoch,"pid",active.pid,flush=True)
    started = time.time()
    environment = index["manifest"]["environment_config"]
    print("TRAINING_STARTED",json.dumps({"first_epoch":first_epoch,"train_windows":len(dataset),
          "validation_windows":len(validation),"parameters":metadata["parameter_count"],
          "cuda_visible_devices":metadata["cuda_visible_devices"]}),flush=True)
    advance_evaluations()
    for epoch in range(first_epoch, training["epochs"]+1):
        epoch_start = time.time()
        generator.manual_seed(config["seed"] + epoch)
        policy.train()
        weighted_loss, count = 0., 0
        for batch_index, raw in enumerate(loader):
            batch = prepare_batch(raw, device)
            optimizer.zero_grad(set_to_none=True)
            loss = policy.compute_loss(batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss epoch {epoch} batch {batch_index}")
            loss.backward(); optimizer.step(); scheduler.step(); ema.step(policy)
            size = len(batch["action"])
            weighted_loss += float(loss.detach()) * size; count += size; global_step += 1
            if epoch == first_epoch and batch_index == 0:
                print("FIRST_VALID_BATCH",float(loss.detach()),"peak_cuda_bytes",torch.cuda.max_memory_allocated(),flush=True)
        averaged.eval()
        validation_loss, validation_count = 0., 0
        with torch.no_grad(), torch.random.fork_rng(devices=[0]):
            for batch_index, raw in enumerate(val_loader):
                torch.manual_seed(910000 + batch_index)
                batch = prepare_batch(raw, device)
                loss = averaged.compute_loss(batch)
                size = len(batch["action"])
                validation_loss += float(loss) * size; validation_count += size
        row = {"epoch": epoch, "global_step": global_step,
               "train_loss": weighted_loss/count, "validation_loss_ema": validation_loss/validation_count,
               "learning_rate": scheduler.get_last_lr()[0], "epoch_wall_s": time.time()-epoch_start,
               "peak_cuda_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
               "peak_cuda_memory_reserved_bytes": torch.cuda.max_memory_reserved()}
        with metric_path.open("a") as stream:
            stream.write(json.dumps(row)+"\n")
        if epoch % training["checkpoint_every_epochs"] == 0 or epoch in config["evaluation"]["epochs"]:
            save_checkpoint(last,epoch,global_step,config,environment,normalization,
                            policy,averaged,ema,optimizer,scheduler)
        if epoch in config["evaluation"]["epochs"]:
            node = checkpoint_dir/f"epoch_{epoch:03d}.pt"
            if not node.exists():
                os.link(last,node)
            if not (output/"evaluation"/f"epoch_{epoch:03d}"/"summary.json").exists() and epoch not in pending:
                pending.append(epoch)
            if not config["evaluation"]["parallel_with_training"]:
                while active is not None or pending:
                    advance_evaluations(wait=True)
        advance_evaluations()
        atomic_json(output/"status.json",{"state":"training","epoch":epoch,"global_step":global_step,
                    "active_evaluation_epoch":active_epoch,"pending_evaluations":pending,**row})
        print("EPOCH_COMPLETE",json.dumps(row),flush=True)
    while active is not None or pending:
        advance_evaluations(wait=True)
    summaries = [json.loads((output/"evaluation"/f"epoch_{epoch:03d}"/"summary.json").read_text())
                 for epoch in config["evaluation"]["epochs"]]
    best = max(summaries,key=lambda row:(row["strict_success_rate"],-row["epoch"]))
    atomic_json(output/"best_checkpoint.json",{"epoch":best["epoch"],
        "strict_success_rate":best["strict_success_rate"],"checkpoint":best["checkpoint"],
        "selection":"maximum strict success on the fixed 50-episode evaluation set; earliest epoch breaks ties"})
    atomic_json(output/"training_complete.json",{"epochs":training["epochs"],"global_step":global_step,
                "this_process_wall_s":time.time()-started,"best":best})
    atomic_json(output/"status.json",{"state":"complete","epoch":training["epochs"],"best_epoch":best["epoch"]})
    print("P4_TRAINING_AND_EVALUATION_COMPLETE",json.dumps(best),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=ROOT/"configs/p4_cnn_dp.yaml")
    args=parser.parse_args()
    train(args.config)

if __name__=="__main__":
    main()
