"""Record actual env.step expert trajectories plus a clearly labeled empty-grasp diagnosis."""
from _rendering import configure_rendering
configure_rendering()
from pathlib import Path
import argparse,json
from dataclasses import asdict
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from so101_sim2real.expert import MonitoredSO101Env,ScriptedExpert,ExpertConfig

LABELS={"pregrasp":"预抓取","descend":"下降","close":"夹紧","lift":"抬升",
        "transfer":"搬运","place":"放置","release":"释放","retreat":"撤离","settle":"稳定判定"}
def font():
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]:
        if Path(p).exists():return ImageFont.truetype(p,14)
    return ImageFont.load_default(size=14)

def record(seed,output,diagnostic=False):
    cfg=ExpertConfig()
    if diagnostic:
        # Deliberate controller-height error only; object, model, reward and step API are unchanged.
        cfg.grasp_above_table=.040
        cfg.approach_rise=.020
        cfg.lift_rise=.020
    env=MonitoredSO101Env(overrides={"image":{"width":256,"height":256}})
    side=mujoco.Renderer(env.model,height=256,width=256)
    camera=mujoco.MjvCamera()
    camera.lookat[:]=[.20,.015,.035];camera.distance=.45;camera.azimuth=125;camera.elevation=-18
    output.parent.mkdir(parents=True,exist_ok=True)
    text_font=font();frames=0;last_frame=None
    expert=None
    writer=imageio.get_writer(output,fps=20,codec="libx264",quality=8,macro_block_size=None)
    def frame(obs,info,phase):
        nonlocal frames,last_frame
        side.update_scene(env.data,camera=camera)
        views=np.concatenate([obs["top_rgb"],obs["wrist_rgb"],side.render()],axis=1)
        canvas=Image.new("RGB",(768,320),(18,22,28));canvas.paste(Image.fromarray(views),(0,0))
        draw=ImageDraw.Draw(canvas)
        for x,label in [(8,"顶视图像"),(264,"腕部图像"),(520,"侧视图像")]:
            draw.text((x,8),label,font=text_font,fill="white",stroke_width=1,stroke_fill="black")
        title="受控空抓诊断（不计入验收）" if diagnostic else "完整专家抓取放置"
        draw.text((8,262),f"{title} | 种子 {seed} | 阶段：{LABELS.get(phase,phase)}",font=text_font,fill="white")
        draw.text((8,288),f"t={info['sim_time']:.2f}s | 方块离桌 {expert.monitor.clearance*1000:.1f}mm"
                  f" | 已验证抬升：{expert.monitor.grasp_verified} | 脱落：{expert.monitor.dropped}",
                  font=text_font,fill="white")
        last_frame=np.asarray(canvas).copy();writer.append_data(last_frame);frames+=1
    try:
        expert=ScriptedExpert(env,cfg,frame_callback=frame)
        result=expert.run(seed)
        if last_frame is not None:
            canvas=Image.fromarray(last_frame);draw=ImageDraw.Draw(canvas)
            draw.rectangle((0,256,768,320),fill=(18,22,28))
            verdict="诊断结果：空抓被正确拒绝" if diagnostic else ("结果：真实抓取放置成功" if result["success"] else "结果：失败")
            draw.text((8,263),verdict,font=text_font,fill=(110,240,150) if result["success"] else (255,190,90))
            draw.text((8,290),f"任务用时 {result['completion_time_s']:.2f}s；结束画面停留 1 秒",font=text_font,fill="white")
            for _ in range(20):writer.append_data(np.asarray(canvas));frames+=1
    finally:
        writer.close();side.close();env.close()
    reader=imageio.get_reader(output);actual=reader.count_frames();reader.get_data(actual-1);metadata=reader.get_meta_data();reader.close()
    assert actual==frames and metadata["fps"]==20
    if diagnostic:
        assert not result["success"] and result["failure_stage"]=="close" and not result["grasp_lift_verified"]
    else:assert result["success"],result
    return {"seed":seed,"scenario":"controlled_empty_grasp" if diagnostic else "representative_success",
            "included_in_acceptance":False,"controller_config":asdict(cfg),"result":result,
            "video_path":str(output),"frames":frames,"fps":20,"size_bytes":output.stat().st_size}

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    videos=[]
    for seed in [31000,31049,31099]:
        videos.append(record(seed,args.output/f"success_seed_{seed}.mp4"))
        print("Recorded success",seed,flush=True)
    videos.append(record(0,args.output/"diagnostic_empty_grasp_seed_0.mp4",diagnostic=True))
    (args.output/"video_manifest.json").write_text(json.dumps(videos,indent=2)+"\n")
    print("Recorded empty-grasp diagnostic, excluded from acceptance",flush=True)
if __name__=="__main__":main()
