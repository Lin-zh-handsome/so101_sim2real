"""Required actual P4 data, optimization, physical metric and closed-loop checks."""
from _rendering import configure_rendering
configure_rendering()
from pathlib import Path
from collections import deque
import argparse, copy, json, time, random
import numpy as np
import torch
import yaml
from torch.utils.data import default_collate
from so101_sim2real.config import ROOT
from so101_sim2real.dataset import HDF5Demonstrations
from so101_sim2real.learning.data import prepare_cache, EpisodeWindows, prepare_batch, observation_batch
from so101_sim2real.learning.policy import make_policy, fit_normalization, make_ema
from so101_sim2real.learning.evaluation import PolicyEvaluationEnv, PhysicalTaskMonitor
from train_diffusion_policy import save_checkpoint, seed_all

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=ROOT/"configs/p4_cnn_dp.yaml")
    args=parser.parse_args()
    config=yaml.safe_load(args.config.read_text())
    output=ROOT/config["output"]
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=True
    seed_all(100)
    index=prepare_cache(ROOT/config["dataset"],output/"cache")
    train=EpisodeWindows(output/"cache","train")
    validation=EpisodeWindows(output/"cache","validation")
    normalization=fit_normalization(train)
    train_seeds={entry["seed"] for entry in train.entries}
    val_seeds={entry["seed"] for entry in validation.entries}
    assert len(train.entries)==180 and len(validation.entries)==20 and not train_seeds&val_seeds
    checked=0
    for dataset in (train,validation):
        for episode_index,entry in enumerate(dataset.entries):
            positions=[i for i,(e,t) in enumerate(dataset.locations) if e==episode_index]
            first,last=dataset[positions[0]],dataset[positions[-1]]
            t=entry["length"]-8
            assert dataset.locations[positions[0]]==(episode_index,0)
            assert dataset.locations[positions[-1]]==(episode_index,t)
            assert torch.equal(first["obs"]["robot_state"][0],first["obs"]["robot_state"][1])
            actual_first=dataset.arrays["action"][entry["action_offset"]]
            actual_current=dataset.arrays["action"][entry["action_offset"]+t]
            assert np.array_equal(first["action"][1].numpy(),actual_first)
            assert np.array_equal(last["action"][1].numpy(),actual_current)
            assert np.array_equal(last["action"][-1].numpy(),
                                  dataset.arrays["action"][entry["action_offset"]+entry["length"]-1])
            checked+=1
    raw=default_collate([train[int(i)] for i in np.linspace(0,len(train)-1,64,dtype=int)])
    device=torch.device("cuda:0")
    batch=prepare_batch(raw,device)
    policy=make_policy(config,normalization).to(device)
    captured={}
    def capture(module,inputs):
        captured.update({key:value.detach().clone() for key,value in inputs[0].items()})
    hook=policy.obs_encoder.register_forward_pre_hook(capture)
    optimizer=torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],lr=1e-4,
                               betas=(.95,.999),weight_decay=1e-6)
    chosen=[train.locations.index(pair) for pair in [(0,15),(1,45),(2,70),(3,110)]]
    tiny=prepare_batch(default_collate([train[i] for i in chosen]),device)
    partial_path=output/"preflight_partial.json"
    if partial_path.exists() and (output/"preflight_resume.pt").exists():
        partial=json.loads(partial_path.read_text())
        saved=torch.load(output/"preflight_resume.pt",map_location=device,weights_only=False)
        policy.load_state_dict(saved["model"]);optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"]["torch"].cpu())
        torch.cuda.set_rng_state_all([value.cpu() for value in saved["rng"]["cuda"]])
        del saved
        initial,final=partial["initial"],partial["final"]
        full_peak,full_batch_time=partial["full_peak"],partial.get("full_batch_time")
        overfit=partial.get("overfit",[])
        hook.remove();captured.clear()
        print("REUSED_COMPLETED_DATA_FORWARD_OVERFIT",initial,final,flush=True)
    else:
        start=time.perf_counter()
        loss=policy.compute_loss(batch)
        assert torch.isfinite(loss)
        loss.backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        full_batch_time=time.perf_counter()-start
        for key in ("top_rgb","wrist_rgb"):
            expected=batch["obs"][key].reshape(-1,3,128,128)*2-1
            assert torch.equal(captured[key],expected)
        hook.remove();captured.clear()
        full_peak=torch.cuda.max_memory_allocated()
        print("DATA_FORWARD_PASSED",len(train),len(validation),"loss",float(loss.detach()),
              "peak_cuda_bytes",full_peak,flush=True)
        def measured_loss():
            policy.eval()
            with torch.no_grad(),torch.random.fork_rng(devices=[0]):
                torch.manual_seed(120000)
                return float(policy.compute_loss(tiny))
        initial=measured_loss()
        overfit=[]
        for step in range(200):
            policy.train()
            optimizer.zero_grad(set_to_none=True)
            value=policy.compute_loss(tiny)
            value.backward();optimizer.step()
            overfit.append(float(value.detach()))
        final=measured_loss()
        assert np.isfinite(overfit).all() and final<initial*.3 and final<.2,(initial,final)
        print("OVERFIT_PASSED",initial,final,flush=True)
    partial_path.write_text(json.dumps({"initial":initial,"final":final,"full_peak":full_peak,
                                        "full_batch_time":full_batch_time,"overfit":overfit},indent=2)+"\n")
    averaged=copy.deepcopy(policy)
    ema=make_ema(averaged);ema.optimization_step=200
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
    checkpoint=output/"preflight_resume.pt"
    save_checkpoint(checkpoint,0,200,config,index["manifest"]["environment_config"],
                    normalization,policy,averaged,ema,optimizer,scheduler)
    def optimization_step():
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        value=policy.compute_loss(tiny);value.backward();optimizer.step()
        return float(value.detach()),next(p for p in policy.parameters() if p.requires_grad and p.numel()).detach().clone()
    expected_loss,expected_param=optimization_step()
    state=torch.load(checkpoint,map_location=device,weights_only=False)
    policy.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"]["torch"].cpu())
    torch.cuda.set_rng_state_all([value.cpu() for value in state["rng"]["cuda"]])
    actual_loss,actual_param=optimization_step()
    resume_error=float((actual_param-expected_param).abs().max())
    assert abs(actual_loss-expected_loss)<1e-5 and resume_error<1e-6
    del state,averaged,ema
    checkpoint.unlink()
    print("RESUME_PASSED",resume_error,flush=True)
    physical=[]
    with HDF5Demonstrations(ROOT/config["dataset"]) as source:
        for episode_id in ["episode_000000","episode_000003"]:
            group=source.file["episodes"][episode_id]
            env=PolicyEvaluationEnv(overrides=index["manifest"]["environment_config"])
            try:
                env.reset(seed=int(group.attrs["seed"]))
                env.physical_monitor=PhysicalTaskMonitor(env,config["evaluation"])
                for action in group["actions"][:]:
                    obs,reward,terminated,truncated,info=env.step(action)
                result=env.physical_monitor.summary(info["is_success"])
                assert result["strict_success"],result
                physical.append({"seed":int(group.attrs["seed"]),**result})
            finally:
                env.close()
    diagnostic_config=copy.deepcopy(index["manifest"]["environment_config"])
    target=diagnostic_config["scene"]["target_xy"]
    diagnostic_config["scene"]["spawn_x"]=[target[0],target[0]]
    diagnostic_config["scene"]["spawn_y"]=[target[1],target[1]]
    env=PolicyEvaluationEnv(overrides=diagnostic_config)
    try:
        obs,info=env.reset(seed=60001)
        env.physical_monitor=PhysicalTaskMonitor(env,config["evaluation"])
        for _ in range(15):
            obs,reward,terminated,truncated,info=env.step(env.cfg["robot"]["home"])
            if terminated or truncated:break
        diagnostic=env.physical_monitor.summary(info["is_success"])
        assert diagnostic["environment_success"] and not diagnostic["strict_success"]
    finally:
        env.close()
    print("PHASE_FREE_PHYSICS_PASSED",flush=True)
    env=PolicyEvaluationEnv(overrides=index["manifest"]["environment_config"])
    policy.eval()
    try:
        obs,info=env.reset(seed=60002)
        env.physical_monitor=PhysicalTaskMonitor(env,config["evaluation"])
        history=deque([obs,obs],maxlen=2)
        with torch.inference_mode():
            for _ in range(2):
                prediction=policy.predict_action(observation_batch([history],device))
                assert prediction["action_pred"].shape==(1,16,6)
                assert prediction["action"].shape==(1,8,6)
                assert torch.equal(prediction["action"],prediction["action_pred"][:,1:9])
                for action in prediction["action"][0].cpu().numpy():
                    obs,reward,terminated,truncated,info=env.step(action)
                    history.append(obs)
                    assert np.isfinite(obs["robot_state"]).all()
                    if terminated or truncated:break
                if terminated or truncated:break
        interface={"control_steps":info["step_count"],"sim_time_s":info["sim_time"],
                   "action_slice":[1,9],"seed":60002}
    finally:
        env.close()
    result={"passed":True,"dataset":str(ROOT/config["dataset"]),
            "train_episodes":len(train.entries),"validation_episodes":len(validation.entries),
            "train_windows":len(train),"validation_windows":len(validation),
            "episode_boundary_cases":checked,"rgb_scaling_verified":True,
            "train_only_normalization":normalization["fit_split"],
            "full_batch_size":64,"full_batch_initial_step_wall_s":full_batch_time,
            "full_batch_peak_cuda_memory_bytes":full_peak,
            "parameter_count":sum(p.numel() for p in policy.parameters()),
            "trainable_parameter_count":sum(p.numel() for p in policy.parameters() if p.requires_grad),
            "overfit":{"steps":200,"batch_size":4,"initial_fixed_validation_loss":initial,
                       "final_fixed_validation_loss":final,"training_losses":overfit},
            "resume":{"next_loss_error":abs(actual_loss-expected_loss),"next_parameter_max_error":resume_error},
            "phase_free_saved_expert_replays":physical,
            "goal_without_grasp_diagnostic":diagnostic,"closed_loop_interface":interface,
            "reserved_evaluation_seeds_used":False}
    (output/"preflight.json").write_text(json.dumps(result,indent=2)+"\n")
    print("P4_PREFLIGHT_COMPLETE",json.dumps({key:value for key,value in result.items() if key not in ["overfit","phase_free_saved_expert_replays"]}),flush=True)

if __name__=="__main__":
    main()
