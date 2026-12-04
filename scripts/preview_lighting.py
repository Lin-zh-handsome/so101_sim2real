"""Matched-state comparison of the original and optional matte-lighting profile."""
from _rendering import configure_rendering
configure_rendering()
from pathlib import Path
import json,argparse
import numpy as np
import mujoco
from PIL import Image,ImageDraw
from record_expert import font
from so101_sim2real.config import ROOT
from so101_sim2real.dataset import HDF5Demonstrations
from so101_sim2real.expert import MonitoredSO101Env,ExpertConfig,PhysicsMonitor

parser=argparse.ArgumentParser()
parser.add_argument("--profile",choices=["matte","soft_gloss"],default="matte")
args=parser.parse_args()
profiles=("before","matte") if args.profile=="matte" else ("matte","soft_gloss")
profile_configs={"matte":"configs/p1_matte_preview.yaml","soft_gloss":"configs/p1_soft_gloss_preview.yaml"}
profile_labels={"before":"当前光照","matte":"上一版：全哑光","soft_gloss":"新预览：保留适度反光"}
out=ROOT/"artifacts"/("lighting_preview" if args.profile=="matte" else "lighting_soft_gloss_preview")
out.mkdir(parents=True,exist_ok=True)
captures={};results={}
with HDF5Demonstrations(ROOT/"datasets/p3/formal_v2/demonstrations.hdf5") as dataset:
    group=dataset.file["episodes/episode_000003"]
    seed=int(group.attrs["seed"]);actions=group["actions"][:]
    expected_state=group["observations/robot_state"][:]
    expected_cube=group["diagnostics/cube_pose"][:]
    expected_time=group["observations/timestamp"][:]
    phases=group["diagnostics/phase"].asstr()[:]
    lift_index=int(np.flatnonzero(group["diagnostics/grasp_lift_verified"][:])[0])
    indices={0:"initial",lift_index:"lift",len(actions):"final"}
    for profile in profiles:
        env=(MonitoredSO101Env(overrides=dataset.manifest["environment_config"]) if profile=="before"
             else MonitoredSO101Env(config_path=ROOT/profile_configs[profile]))
        renderer=mujoco.Renderer(env.model,height=384,width=384)
        config=ExpertConfig(**dataset.manifest["expert_config"])
        env.monitor=None;obs,info=env.reset(seed=seed);env.monitor=PhysicsMonitor(env,config)
        maximum_state=0.;maximum_cube=0.;maximum_time=0.;signals=True
        captures[profile]={}
        def capture(index):
            if index not in indices:return
            label=indices[index]
            frame={}
            for name,camera in [("top","top_cam"),("wrist","wrist_cam")]:
                renderer.update_scene(env.data,camera=camera)
                array=renderer.render().copy()
                frame[name]=array
                Image.fromarray(array).save(out/f"{profile}_{name}_{label}.png")
            captures[profile][label]=frame
        def measure(index):
            return (float(np.max(np.abs(obs["robot_state"]-expected_state[index]))),
                    float(np.max(np.abs(env.diagnostics()["cube_pose"]-expected_cube[index]))),
                    abs(float(info["sim_time"])-expected_time[index]))
        capture(0)
        errors=measure(0);maximum_state,maximum_cube,maximum_time=errors
        try:
            for t,action in enumerate(actions):
                env.monitor.phase=str(phases[t])
                obs,reward,terminated,truncated,info=env.step(action)
                errors=measure(t+1)
                maximum_state=max(maximum_state,errors[0]);maximum_cube=max(maximum_cube,errors[1]);maximum_time=max(maximum_time,errors[2])
                signals &= reward==float(group["rewards"][t]) and terminated==bool(group["terminated"][t]) and truncated==bool(group["truncated"][t])
                capture(t+1)
            physical=env.monitor.summary()
            success=bool(info["is_success"] and physical["grasp_lift_verified"] and not physical["dropped"]
                         and not physical["numeric_failure"] and physical["max_robot_penetration_m"]<=.002
                         and physical["max_cube_table_penetration_m"]<=.002)
            assert success and maximum_state<1e-6 and maximum_cube<1e-6 and maximum_time<1e-9 and signals
            image=captures[profile]["initial"]["top"]
            results[profile]={"strict_replay_success":success,"max_state_error_rad":maximum_state,
                              "max_cube_pose_error":maximum_cube,"max_timestamp_error_s":maximum_time,
                              "reward_terminal_signals_equal":bool(signals),
                              "top_initial_near_white_fraction":float(np.mean(np.all(image>=250,axis=2))),
                              "top_initial_mean_rgb":image.mean(axis=(0,1)).tolist(),
                              "top_initial_max_channel":int(image.max())}
        finally:renderer.close();env.close()
    results["seed"]=seed;results["lift_observation_index"]=lift_index
    results["formal_dataset_modified"]=False
    results["preview_config"]=profile_configs[args.profile]
    rows=[("top","initial","顶视：初始观测"),("top","lift","顶视：真实抬升"),("wrist","lift","腕部：真实抬升")]
    canvas=Image.new("RGB",(768,52+len(rows)*416),(25,29,35));draw=ImageDraw.Draw(canvas);text_font=font()
    draw.text((75,14),profile_labels[profiles[0]],font=text_font,fill="white")
    draw.text((455,14),profile_labels[profiles[1]],font=text_font,fill="white")
    for row,(camera,phase,label) in enumerate(rows):
        y=52+row*416
        draw.text((8,y),label,font=text_font,fill="white")
        canvas.paste(Image.fromarray(captures[profiles[0]][phase][camera]),(0,y+26))
        canvas.paste(Image.fromarray(captures[profiles[1]][phase][camera]),(384,y+26))
    canvas.save(out/"comparison.png")
    (out/"comparison_metrics.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results),flush=True)
