"""USB-only camera comparison using the same actual expert states at native resolutions."""
import os
os.environ.setdefault("MUJOCO_GL","egl");os.environ.setdefault("MUJOCO_EGL_DEVICE_ID","0")
from pathlib import Path
from copy import deepcopy
import json,csv
import numpy as np,mujoco,yaml
from PIL import Image,ImageDraw,ImageFont
from so101_sim2real.config import ROOT,load_config
from so101_sim2real.usb_env import SO101USBInsertionEnv
from so101_sim2real.usb_expert import USBInsertionExpert

OUT=ROOT/"experiments/usb_p3_v1/visual";OUT.mkdir(parents=True,exist_ok=True)
def look_quat(position,target,up):
    z=np.asarray(position)-np.asarray(target);z=z/np.linalg.norm(z)
    x=np.cross(np.asarray(up),z);x=x/np.linalg.norm(x);y=np.cross(z,x)
    q=np.zeros(4);mujoco.mju_mat2Quat(q,np.column_stack([x,y,z]).ravel())
    return q.tolist()

def profiles():
    base=load_config(ROOT/"configs/usb_insertion.yaml")
    choices={"legacy":deepcopy(base)}
    top=[.30,-.10,.22]
    for name,pos,fovy in [
        ("refocus",[-.00296,.05436,-.05310],45),
        ("offset",[.002,.075,-.065],45),
        ("low_offset",[.004,.075,-.080],50)]:
        c=deepcopy(base)
        c["camera"].update(top_pos=top,top_quat=look_quat(top,[.215,-.015,.035],[-1,0,0]),top_fovy=40,
            wrist_pos=pos,wrist_quat=look_quat(pos,[.004,0,-.128],[0,1,0]),wrist_fovy=fovy)
        choices[name]=c
    for name,top in [("opposed",[.215,-.165,.18]),("side_top",[.27,-.16,.16])]:
        c=deepcopy(choices["low_offset"])
        c["camera"].update(top_pos=top,top_quat=look_quat(top,[.215,-.015,.035],[-1,0,0]),top_fovy=35)
        choices[name]=c
    return choices

def save_states():
    cache=OUT/"physics_states.npz"
    if cache.exists():
        with np.load(cache) as data:
            return [{key:(str(data[key][i]) if key=="phase" else int(data[key][i]) if key=="seed" else data[key][i].copy())
                for key in data.files} for i in range(len(data["seed"]))]
    env=SO101USBInsertionEnv();states=[];results=[]
    try:
        for seed in range(99000,99005):
            saved=set()
            def callback(obs,info,phase,action):
                label=None
                if phase=="approach" and .95<=info["sim_time"]<=1.01:label="approach"
                if phase=="align" and 2.15<=info["sim_time"]<=2.21:label="align"
                if phase=="insert" and info["insertion_depth_m"]>=.002:label="insert"
                if label is None or label in saved:return
                saved.add(label)
                states.append({"seed":seed,"phase":label,"qpos":env.data.qpos.copy(),
                    "qvel":env.data.qvel.copy(),"ctrl":env.data.ctrl.copy(),"time":float(env.data.time),
                    "socket_xy":env.model.body_pos[env.fixture_body_id,:2].copy(),
                    "depth":info["insertion_depth_m"]})
            result=USBInsertionExpert(env,callback=callback).run(seed)
            results.append(result)
            if not result["success"] or len(saved)!=3:raise RuntimeError("Visual probe did not complete")
    finally:env.close()
    (OUT/"probe_results.json").write_text(json.dumps(results,indent=2)+"\n")
    np.savez_compressed(OUT/"physics_states.npz",qpos=np.array([s["qpos"] for s in states]),
        qvel=np.array([s["qvel"] for s in states]),ctrl=np.array([s["ctrl"] for s in states]),
        time=np.array([s["time"] for s in states]),socket_xy=np.array([s["socket_xy"] for s in states]),
        seed=np.array([s["seed"] for s in states]),phase=np.array([s["phase"] for s in states]))
    return states

def aperture_visibility(env,camera_id):
    cam=env.data.cam_xpos[camera_id].copy()
    entry=env.data.site("usb_entry").xpos.copy()
    rotation=env.data.body("usb_socket").xmat.reshape(3,3)
    visible=0;total=0;groups=np.array([1,1,1,0,0,0],dtype=np.uint8)
    for x in np.linspace(-.0058,.0058,12):
        for y in np.linspace(-.00205,.00205,8):
            point=entry+rotation@np.array([x,y,0.])
            direction=point-cam;distance=np.linalg.norm(direction);direction/=distance
            geom=np.zeros(1,dtype=np.int32)
            hit=mujoco.mj_ray(env.model,env.data,cam,direction,groups,1,-1,geom)
            visible+=bool(hit<0 or hit>=distance-.0003);total+=1
    return visible/total

def main():
    states=save_states();rows=[];choices=profiles()
    for profile,config in choices.items():
        for resolution in [128,256]:
            cfg=deepcopy(config);cfg["image"]={"width":resolution,"height":resolution}
            env=SO101USBInsertionEnv(overrides=cfg)
            renderer=mujoco.Renderer(env.model,height=resolution,width=resolution)
            metal=[i for i in env.plug_geom_ids if env.model.geom(i).name.startswith(("usb_peg_ring","usb_peg_back"))]
            tongue=env.model.geom("usb_island_0").id;case=env.model.geom("usb_handle_0").id
            socket=[i for i in env.socket_geom_ids if env.model.geom(i).name.startswith("usb_plate")]
            try:
                for state in states:
                    env.model.body_pos[env.fixture_body_id,:2]=state["socket_xy"]
                    env.data.qpos[:]=state["qpos"];env.data.qvel[:]=state["qvel"]
                    env.data.ctrl[:]=state["ctrl"];env.data.time=state["time"]
                    mujoco.mj_forward(env.model,env.data)
                    for camera in ["top_cam","wrist_cam"]:
                        renderer.update_scene(env.data,camera=camera);rgb=renderer.render().copy()
                        target=OUT/profile/str(resolution);target.mkdir(parents=True,exist_ok=True)
                        path=target/f"{state['seed']}_{state['phase']}_{camera}.png"
                        Image.fromarray(rgb).save(path)
                        renderer.enable_segmentation_rendering()
                        renderer.update_scene(env.data,camera=camera);seg=renderer.render().copy()
                        renderer.disable_segmentation_rendering()
                        valid=seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)
                        ids=np.where(valid,seg[:,:,0],-1)
                        rows.append({"profile":profile,"resolution":resolution,"seed":state["seed"],
                            "phase":state["phase"],"camera":camera,"metal_pixels":int(np.isin(ids,metal).sum()),
                            "socket_rim_pixels":int(np.isin(ids,socket).sum()),"tongue_pixels":int((ids==tongue).sum()),
                            "housing_fraction":float((ids==case).mean()),
                            "aperture_visible_fraction":aperture_visibility(env,env.model.camera(camera).id),
                            "image":str(path.relative_to(ROOT))})
            finally:renderer.close();env.close()
            print("RENDERED",profile,resolution,flush=True)
    with (OUT/"visibility.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for profile in choices:
        for resolution in [128,256]:
            for camera in ["top_cam","wrist_cam"]:
                part=[x for x in rows if x["profile"]==profile and x["resolution"]==resolution and x["camera"]==camera]
                summary.append({"profile":profile,"resolution":resolution,"camera":camera,
                    **{key+"_min":min(x[key] for x in part) for key in ["metal_pixels","socket_rim_pixels","tongue_pixels","aperture_visible_fraction"]},
                    **{key+"_mean":float(np.mean([x[key] for x in part])) for key in ["metal_pixels","socket_rim_pixels","housing_fraction","aperture_visible_fraction"]}})
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    fonts=list(Path("/usr/share/fonts").rglob("*CJK*Regular*"))
    font=ImageFont.truetype(str(fonts[0]),18) if fonts else ImageFont.load_default()
    for profile in choices:
        for resolution in [128,256]:
            canvas=Image.new("RGB",(768,566),(22,25,30));draw=ImageDraw.Draw(canvas)
            for i,phase in enumerate(["approach","align","insert"]):
                for j,camera in enumerate(["top_cam","wrist_cam"]):
                    frame=Image.open(OUT/profile/str(resolution)/f"99000_{phase}_{camera}.png")
                    if resolution==128:frame=frame.resize((256,256),resample=Image.Resampling.NEAREST)
                    canvas.paste(frame,(256*i,28+256*j))
                draw.text((256*i+8,5),{"approach":"接近","align":"对准","insert":"插入"}[phase],font=font,fill="white")
            draw.text((8,542),f"{profile} | {resolution}×{resolution} | 上：顶视  下：腕部",font=font,fill="white")
            canvas.save(OUT/f"gallery_{profile}_{resolution}.jpg",quality=90)
    for name,cfg in choices.items():
        (OUT/f"candidate_{name}.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":main()
