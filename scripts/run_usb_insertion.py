"""USB expert evaluation and compact actual-physics video; artifacts stay on server."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID","0")
import argparse,json
from pathlib import Path
import numpy as np
import mujoco,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from so101_sim2real.config import ROOT
from so101_sim2real.usb_env import SO101USBInsertionEnv
from so101_sim2real.usb_expert import USBInsertionExpert

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,default=91000)
    ap.add_argument("--episodes",type=int,default=1);ap.add_argument("--fixed",action="store_true")
    ap.add_argument("--video",action="store_true");ap.add_argument("--verbose",action="store_true")
    ap.add_argument("--output",default="experiments/usb_insertion_v1/fixed_demo")
    args=ap.parse_args();out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    env=SO101USBInsertionEnv();rows=[]
    try:
        for seed in range(args.seed,args.seed+args.episodes):
            writer=renderer=None
            if args.video:
                renderer=mujoco.Renderer(env.model,height=320,width=320)
                writer=imageio.get_writer(out/f"seed_{seed}.mp4",fps=20,codec="libx264",quality=7,
                    macro_block_size=None,ffmpeg_params=["-movflags","+faststart"])
            fonts=list(Path("/usr/share/fonts").rglob("*CJK*Regular*"))+list(Path("/usr/share/fonts").rglob("wqy-zenhei.ttc"))
            font=ImageFont.truetype(str(fonts[0]),18) if fonts else ImageFont.load_default()
            def capture(obs,info,phase,action):
                if phase=="initial" or info["is_success"]:
                    suffix="initial" if phase=="initial" else "inserted"
                    for name in ["top_rgb","wrist_rgb"]:
                        Image.fromarray(obs[name]).save(out/f"seed_{seed}_{name}_{suffix}.png")
                if writer is None:return
                close=mujoco.MjvCamera();entry=env.data.site("usb_entry").xpos
                close.lookat[:]=entry+[0,0,.012];close.distance=.105;close.azimuth=132;close.elevation=-15
                frames=[]
                for cam in ["top_cam","wrist_cam",close]:
                    renderer.update_scene(env.data,camera=cam);frames.append(renderer.render().copy())
                canvas=Image.new("RGB",(960,368),(20,23,28))
                canvas.paste(Image.fromarray(np.concatenate(frames,axis=1)),(0,0))
                draw=ImageDraw.Draw(canvas)
                for x,label in [(6,"顶视"),(326,"腕部"),(646,"插口近景")]:
                    draw.text((x,5),label,font=font,fill="white",stroke_width=1,stroke_fill="black")
                draw.text((9,324),"USB-A 插入",font=font,fill="white")
                draw.text((9,346),"动作（弧度） "+"  ".join(f"{x:+.4f}" for x in action),font=font,fill="white")
                writer.append_data(np.array(canvas))
                if phase=="initial":
                    canvas.save(out/f"seed_{seed}_initial.jpg",quality=90)
                if info["is_success"]:
                    canvas.save(out/f"seed_{seed}_inserted.jpg",quality=90)
                    for _ in range(20):writer.append_data(np.array(canvas))
            expert=USBInsertionExpert(env,callback=capture,verbose=args.verbose)
            try:
                row=expert.run(seed,{"randomize":not args.fixed})
            except Exception as exc:
                row={"seed":seed,"success":False,"failure":repr(exc),"failure_stage":"reset"}
            finally:
                if writer:writer.close()
                if renderer:renderer.close()
            if hasattr(expert,"actions"):
                np.savez_compressed(out/f"seed_{seed}_trace.npz",actions=np.array(expert.actions),
                    robot_state=np.array(expert.states),plug_pose=np.array(expert.poses))
                (out/f"seed_{seed}_metrics.json").write_text(json.dumps(expert.metrics,indent=2)+"\n")
            rows.append(row);(out/f"seed_{seed}.json").write_text(json.dumps(row,indent=2)+"\n")
            print(json.dumps(row),flush=True)
        summary={"episodes":len(rows),"successes":sum(bool(x["success"]) for x in rows),
            "success_rate":sum(bool(x["success"]) for x in rows)/len(rows),"rows":rows}
        (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    finally:env.close()

if __name__=="__main__":main()
