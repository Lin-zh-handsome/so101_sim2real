"""P1 joint motion / gripper actuation video, not a scripted pick-and-place expert."""
import os
from _rendering import configure_rendering
configure_rendering()
from pathlib import Path
import argparse
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw
from so101_sim2real import SO101PickPlaceEnv

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--human",action="store_true",help="Open the native MuJoCo viewer; requires DISPLAY")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[1]/"artifacts"/"demo")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    env=SO101PickPlaceEnv(render_mode="human" if args.human else "rgb_array",
                          overrides={"image":{"width":256,"height":256}})
    try:
        obs,_=env.reset(seed=args.seed)
        for key in ("top_rgb","wrist_rgb"): Image.fromarray(obs[key]).save(args.output/f"{key}.png")
        home=np.array(env.cfg["robot"]["home"],dtype=float)
        with imageio.get_writer(args.output/"joint_motion_and_gripper.mp4",fps=20,
                                codec="libx264",quality=8,macro_block_size=None) as writer:
            for step in range(200):
                action=home.copy()
                action[:5]+=.15*np.sin(2*np.pi*step/160+np.arange(5))
                closed=env.cfg["robot"]["gripper_closed"]
                opened=env.cfg["robot"]["gripper_open"]
                action[-1]=(opened+closed)/2+(opened-closed)/2*np.cos(2*np.pi*step/80)
                obs,_,term,trunc,info=env.step(action)
                frame=Image.fromarray(np.concatenate([obs["top_rgb"],obs["wrist_rgb"]],axis=1))
                draw=ImageDraw.Draw(frame)
                draw.text((8,8),"TOP RGB",fill="white",stroke_width=1,stroke_fill="black")
                draw.text((264,8),"WRIST RGB",fill="white",stroke_width=1,stroke_fill="black")
                draw.text((8,236),f"P1 actuator demo | t={info['sim_time']:.2f}s",fill="white",
                          stroke_width=1,stroke_fill="black")
                writer.append_data(np.array(frame))
                if term or trunc: break
    finally: env.close()
    print("Demo artifacts:",args.output,flush=True)
if __name__=="__main__": main()
