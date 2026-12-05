"""Render the actual initialized USB environment without changing its configuration."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID","0")
import json
import numpy as np
import mujoco
from PIL import Image
from so101_sim2real.config import ROOT
from so101_sim2real.usb_env import SO101USBInsertionEnv

def main():
    out=ROOT/"experiments/usb_insertion_v1";out.mkdir(parents=True,exist_ok=True)
    env=SO101USBInsertionEnv()
    renderer=mujoco.Renderer(env.model,height=480,width=480)
    try:
        obs,info=env.reset(seed=91000,options={"randomize":False})
        entry=env.data.site("usb_entry").xpos.copy();views=[]
        for label,look,distance,az,el in [
            ("overview",[.13,0,.09],.47,130,-23),
            ("closeup",entry+[0,0,.018],.13,135,-18)]:
            cam=mujoco.MjvCamera();cam.lookat[:]=look;cam.distance=distance
            cam.azimuth=az;cam.elevation=el
            renderer.update_scene(env.data,camera=cam);frame=renderer.render().copy()
            Image.fromarray(frame).save(out/(label+".png"));views.append(frame)
        for name in ["top_rgb","wrist_rgb"]:
            Image.fromarray(obs[name]).save(out/(name+"_initial.png"))
        Image.fromarray(np.concatenate(views,axis=1)).save(out/"scene_preview.jpg",quality=90)
        (out/"preview_measurements.json").write_text(json.dumps(info,indent=2)+"\n")
        print(out/"scene_preview.jpg")
    finally:renderer.close();env.close()

if __name__=="__main__":main()
