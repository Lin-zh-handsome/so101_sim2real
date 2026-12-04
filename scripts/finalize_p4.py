"""Create final P4 evidence and report after all 250 training epochs and evaluations."""
from _rendering import configure_rendering
configure_rendering()
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import Counter
import argparse, csv, json, os, shutil, subprocess, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import imageio.v2 as imageio
import mujoco
from PIL import Image, ImageDraw
from record_expert import font
from so101_sim2real.config import ROOT
from so101_sim2real.learning.evaluation import PolicyEvaluationEnv, PhysicalTaskMonitor

def figure_font():
    for path in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams["axes.unicode_minus"]=False

def record_trace(row, metadata, config, output):
    seed=int(row["seed"])
    trace=np.load(row["trace_file"])
    env=PolicyEvaluationEnv(overrides=metadata["environment_config"])
    renderer=mujoco.Renderer(env.model,height=256,width=256)
    side=mujoco.MjvCamera()
    side.lookat[:]=[.20,.015,.035];side.distance=.45;side.azimuth=125;side.elevation=-18
    path=output/f"best_epoch_{int(row['epoch']):03d}_seed_{seed}.mp4"
    writer=imageio.get_writer(path,fps=20,codec="libx264",quality=8,
                             macro_block_size=None,ffmpeg_params=["-movflags","+faststart"])
    text_font=font()
    frames=0;last=None;maximum_state=0.;maximum_cube=0.
    def capture(info,final=False):
        nonlocal frames,last
        views=[]
        for camera in ["top_cam","wrist_cam",side]:
            renderer.update_scene(env.data,camera=camera);views.append(renderer.render().copy())
        canvas=Image.new("RGB",(768,352),(18,22,28))
        canvas.paste(Image.fromarray(np.concatenate(views,axis=1)),(0,0))
        draw=ImageDraw.Draw(canvas)
        for x,label in [(8,"顶视图像"),(264,"腕部图像"),(520,"侧视图像")]:
            draw.text((x,8),label,font=text_font,fill="white",stroke_width=1,stroke_fill="black")
        monitor=env.physical_monitor
        draw.text((8,262),f"卷积扩散策略闭环动作回放 | 第{int(row['epoch'])}轮 | 初态编号{seed}",
                  font=text_font,fill="white")
        verified="是" if monitor.lifted else "否";dropped="是" if monitor.dropped else "否"
        draw.text((8,290),f"t={info['sim_time']:.2f}s | 方块离桌{monitor.clearance*1000:.1f}mm"
                  f" | 已验证抬升：{verified} | 脱落：{dropped}",font=text_font,fill="white")
        if final:
            label="真实抓取放置成功" if monitor.summary(info["is_success"])["strict_success"] else "本回合未达到严格成功条件"
        else:
            label="双相机视觉与六维关节状态输入 | 连续执行8步后重新规划 | 原速"
        draw.text((8,318),label,font=text_font,fill=(110,240,150) if final else "white")
        last=np.asarray(canvas).copy();writer.append_data(last);frames+=1
    try:
        obs,info=env.reset(seed=seed)
        env.physical_monitor=PhysicalTaskMonitor(env,config["evaluation"])
        capture(info)
        for index,action in enumerate(trace["actions"]):
            obs,reward,terminated,truncated,info=env.step(action)
            maximum_state=max(maximum_state,float(np.max(np.abs(obs["robot_state"]-trace["robot_state"][index+1]))))
            maximum_cube=max(maximum_cube,float(np.max(np.abs(env.diagnostics()["cube_pose"]-trace["cube_pose"][index+1]))))
            capture(info)
        physical=env.physical_monitor.summary(info["is_success"])
        expected=str(row["strict_success"]).lower()=="true"
        if maximum_state>1e-6 or maximum_cube>1e-6 or physical["strict_success"]!=expected:
            raise RuntimeError("Representative saved-action video does not match evaluated trajectory")
        capture(info,final=True)
        for _ in range(19):
            writer.append_data(last);frames+=1
    finally:
        writer.close();renderer.close();env.close();trace.close()
    reader=imageio.get_reader(path)
    decoded=sum(1 for frame in reader);reader.close()
    if decoded!=frames:raise RuntimeError("Video decode incomplete")
    return {"seed":seed,"epoch":int(row["epoch"]),"strict_success":expected,
            "path":str(path),"frames":frames,"fps":20,"size_bytes":path.stat().st_size,
            "max_robot_state_error_rad":maximum_state,"max_cube_pose_error":maximum_cube}

def finalize(config_path,publish):
    import yaml
    config=yaml.safe_load(config_path.read_text())
    output=ROOT/config["output"]
    complete=json.loads((output/"training_complete.json").read_text())
    losses=[json.loads(line) for line in (output/"losses.jsonl").read_text().splitlines() if line]
    if [row["epoch"] for row in losses]!=list(range(1,251)):
        raise RuntimeError("250 complete, distinct training epochs are required")
    summaries=[json.loads((output/"evaluation"/f"epoch_{epoch:03d}"/"summary.json").read_text())
               for epoch in config["evaluation"]["epochs"]]
    if any(summary["episodes"]!=50 or summary["seeds"]!=config["evaluation"]["seeds"] for summary in summaries):
        raise RuntimeError("Every node must contain the requested fixed 50 episodes")
    metadata=json.loads((output/"run_metadata.json").read_text())
    best=json.loads((output/"best_checkpoint.json").read_text())
    best_summary=next(summary for summary in summaries if summary["epoch"]==best["epoch"])
    result_dir=ROOT/"results/p4"
    figure_dir=result_dir/"figures";figure_dir.mkdir(parents=True,exist_ok=True)
    for name in ["run_metadata.json","normalization_train_only.json","preflight.json",
                 "best_checkpoint.json","training_complete.json","resource_samples.jsonl"]:
        shutil.copyfile(output/name,result_dir/name)
    shutil.copyfile(config_path,result_dir/"training_config.yaml")
    epoch_rows=[]
    for summary in summaries:
        dest=result_dir/"evaluation"/f"epoch_{summary['epoch']:03d}";dest.mkdir(parents=True,exist_ok=True)
        for name in ["summary.json","episodes.csv"]:
            shutil.copyfile(output/"evaluation"/f"epoch_{summary['epoch']:03d}"/name,dest/name)
        with (dest/"episodes.csv").open() as stream:epoch_rows.extend(list(csv.DictReader(stream)))
    with (result_dir/"evaluation_all_episodes.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(epoch_rows[0]));writer.writeheader();writer.writerows(epoch_rows)
    with (result_dir/"losses.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(losses[0]));writer.writeheader();writer.writerows(losses)
    (result_dir/"evaluation_summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
    figure_font()
    epochs=[row["epoch"] for row in losses]
    fig,ax=plt.subplots(figsize=(9,4))
    ax.plot(epochs,[row["train_loss"] for row in losses],label="训练损失（原始权重）",lw=1.5)
    ax.plot(epochs,[row["validation_loss_ema"] for row in losses],label="验证损失（指数移动平均权重）",lw=1.5)
    ax.set(xlabel="训练轮次",ylabel="噪声预测均方误差（对数轴）",title="卷积扩散策略训练与验证")
    ax.set_yscale("log");ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(figure_dir/"loss_curves.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5))
    for key,label,style in [("strict_success_rate","严格抓取放置成功","-o"),
                            ("environment_success_rate","原环境奖励成功","--s"),
                            ("grasped_rate","双侧稳定夹持","-^"),("lifted_rate","真实抬升","-d")]:
        ax.plot([s["epoch"] for s in summaries],[100*s[key] for s in summaries],style,label=label)
    for summary in summaries:
        ax.annotate(f"{summary['strict_successes']}/50",
            (summary["epoch"],100*summary["strict_success_rate"]),xytext=(0,8),textcoords="offset points",ha="center")
    ax.set(xlabel="训练轮次",ylabel="比例（%）",ylim=(-3,110),
           xticks=config["evaluation"]["epochs"],title="固定50个独立初态的闭环评测")
    ax.grid(alpha=.2);ax.legend(loc="best");fig.tight_layout()
    fig.savefig(figure_dir/"closed_loop_curves.png",dpi=160);plt.close(fig)
    best_rows=[row for row in epoch_rows if int(row["epoch"])==best["epoch"]]
    success=[row for row in best_rows if row["strict_success"].lower()=="true"]
    failure=[row for row in best_rows if row["strict_success"].lower()!="true"]
    selected=[]
    if success:selected.append(success[0])
    if failure:selected.append(failure[0])
    if len(selected)<2:
        selected.append((success or failure)[-1])
    videos=output/"videos";videos.mkdir(exist_ok=True)
    video_records=[record_trace(row,metadata,config,videos) for row in selected]
    (videos/"manifest.json").write_text(json.dumps(video_records,indent=2)+"\n")
    (result_dir/"video_manifest.json").write_text(json.dumps(video_records,indent=2)+"\n")
    peak=max(row["peak_cuda_memory_allocated_bytes"] for row in losses)/1024**3
    reserved=max(row["peak_cuda_memory_reserved_bytes"] for row in losses)/1024**3
    start=json.loads((output/"pipeline_start.json").read_text())["started_unix"]
    elapsed=(time.time()-start)/3600
    failure_counts=dict(Counter(row["failure"] for row in failure))
    (result_dir/"best_failure_counts.json").write_text(json.dumps(failure_counts,indent=2)+"\n")
    date=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    table=[]
    for summary in summaries:
        duration=summary["mean_successful_task_time_s"]
        duration_text=f"{duration:.3f}" if duration is not None else "无成功回合"
        table.append(f"| {summary['epoch']} | {summary['strict_successes']}/50 ({summary['strict_success_rate']:.0%}) | "
                     f"{summary['environment_success_rate']:.0%} | {summary['grasped_rate']:.0%} | "
                     f"{summary['lifted_rate']:.0%} | {duration_text} | "
                     f"{summary['inference_batch_latency_ms']['mean']:.1f} |")
    failure_text="；".join(f"{name}：{count}" for name,count in failure_counts.items()) or "本节点50回合均严格成功"
    video_text="\n".join(f"- 初态{row['seed']}：{'严格成功' if row['strict_success'] else '未严格成功'}，"
                         f"服务器视频 \u0060{row['path']}\u0060。" for row in video_records)
    report=f"""# P4 卷积扩散策略基线报告

日期：{date}（北京时间）

## 结论

已完成训练种子0的250轮训练，以及第50、100、150、200、250轮各50回合的闭环评测。
按严格成功率选择的最佳节点是 **第{best['epoch']}轮，{best_summary['strict_successes']}/50，{best_summary['strict_success_rate']:.0%}**。
最佳节点真实夹持率{best_summary['grasped_rate']:.0%}，真实抬升率{best_summary['lifted_rate']:.0%}。
全部五个节点模型检查点、完整训练恢复状态、逐回合记录和代表性视频已保存服务器。

最佳模型检查点：\u0060{best['checkpoint']}\u0060。

## 数据与模型

采用用户确认的柔和反光版 \u0060datasets/p3/formal_soft_gloss_v1/demonstrations.hdf5\u0060，180条训练、20条验证。
原始训练/验证划分保持不变。模型仅输入两路128×128图像及六维关节状态，输出六维绝对关节目标，单位为弧度。
滑动窗口不跨回合；训练窗口{metadata['train_windows']:,}个，验证窗口{metadata['validation_windows']:,}个。
归一化仅由训练集动作时刻的状态与动作拟合，参数随模型检查点保存。

使用官方 [Stanford Diffusion Policy（扩散策略）](https://github.com/real-stanford/diffusion_policy)
提交 \u00605ba07ac6661db573af695b419a7947ecb704690f\u0060 的原始网络、策略、归一化及移动平均组件，MIT许可证。
上游文件未修改，副本与许可证见 \u0060vendor/stanford_diffusion_policy/\u0060。

两路独立 ResNet18（18层残差网络）各输出512维，与六维状态拼接后每帧1030维，两帧组成2060维条件。
去噪网络为 Conditional 1D U-Net（条件一维U形网络），采用上游类默认通道[256,512,1024]、扩散步嵌入256维；
该默认宽度适配单张24GB显卡，未修改网络结构。总参数{metadata['parameter_count']:,}，可训练参数{metadata['trainable_parameter_count']:,}。
视觉编码器从随机权重训练，使用官方组归一化和112×112随机裁剪，评测用中心裁剪。
原始图像只执行一次除以255，再应用官方固定线性归一化映射到[-1,1]。

| 配置 | 实际值 |
|---|---|
| 观测 / 预测 / 执行步长 | 2 / 16 / 8 |
| DDPM（去噪扩散概率模型）训练 / 推理步数 | 100 / 100 |
| 批量大小 / 最大学习率 | 64 / 1e-4 |
| 优化器 | AdamW（带权重衰减的自适应优化器），系数[0.95,0.999]，权重衰减1e-6 |
| 学习率调度 | 500步预热、余弦衰减，沿用官方设置 |
| 训练轮数 / 训练种子 | 250 / 0 |
| 评测权重 | EMA（指数移动平均），幂指数0.75、最大衰减0.9999 |
| 数值精度 | 32位浮点，启用英伟达张量浮点加速 |
| 训练设备 | {metadata['device']}，仅1张 |
| 训练过程峰值已分配 / 已预留显存 | {peak:.2f} / {reserved:.2f} GiB |
| 本轮训练与评测实际经过时间 | 约{elapsed:.2f}小时 |
| 优化更新总数 | {complete['global_step']:,} |

训练与批量评测在同一张卡上并行调度，未扩展到第二张卡。
显存数值为训练进程实际测得的峰值；每小时整卡采样另保存在 \u0060resource_samples.jsonl\u0060。

## 时间对齐与训练前检查

窗口遵循上游首尾填充约定：前置填充1步、后置填充7步，填充值重复当前回合边界。
输入为上一时刻与当前时刻观测；预测序列索引1对应当前动作，实际执行索引[1:9]。
推理每执行8步重新规划，历史保留每个控制步的最近两帧。

真实数据加载、200个回合的边界检查、批量64前向反向、200步小批量过拟合、训练状态恢复、
物理监测和闭环接口均通过，详见 \u0060results/p4/preflight.json\u0060。
小批量固定验证损失从1.57350降至0.156465。
恢复后的下一步损失误差0，参数最大误差3.73×10^-9。
两个保存专家动作的物理回放通过；目标区内没有抓取/抬升的控制诊断被严格判据拒绝。
正式评测前的接口调试只使用60000段种子，没有使用53000段正式初态。

## 闭环结果

所有节点使用相同独立种子53000～53049，共250个回合；53050～53099保留未使用。
保留原环境奖励成功率，同时以独立物理判据得到严格成功率。
最佳节点按这组50初态的严格成功率选取，相同时选择较早节点。

| 训练轮次 | 严格成功 | 环境奖励成功率 | 真实夹持率 | 真实抬升率 | 成功任务平均用时/秒 | 批量推理平均延迟/毫秒 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

推理延迟为实际双相机预处理及完整100步去噪的批量调用耗时，通常同时服务8个环境；
训练与评测共享显卡，延迟包含实际调度等待。各节点中位数、95百分位和末批数量见机器可读记录。

独立物理监测逐物理步读取接触和物体状态，不访问专家阶段标签。
真实夹持要求两侧指爪各至少0.02N接触并持续0.10秒；
真实抬升要求方块底面离桌至少20mm、无桌面接触且双侧夹持持续0.20秒。
离开夹持超过0.15秒且非目标支撑/近台面释放，判为搬运脱落。
严格成功还要求目标区内放置、释放及稳定0.5秒，且无数值异常或超过2mm的严重碰撞。
只推动方块进入目标区无法满足真实抬升要求。

最佳节点失败分类：{failure_text}。
分类反映可观测的物理事件；完整接触、抬升、释放、脱落与耗时记录见逐回合表。

![训练与验证损失](results/p4/figures/loss_curves.png)

![闭环评测](results/p4/figures/closed_loop_curves.png)

## 恢复、视频与交付

每5轮保存模型、移动平均权重、优化器、学习率调度、随机数状态及归一化参数；
完整保留5个评测节点模型。训练从最近完整轮次恢复，未完整提交的后续损失行在恢复时重新计算。
评测按不超过8个环境的独立进程分片，完成分片原子落盘，中断后仅补跑未完成分片。
训练和评测采用各自独立随机数状态；各节点使用相同去噪采样种子安排。

代表视频依据真实闭环产生的保存动作回放生成；机器人和方块状态再次比对通过，画面包含顶视、腕部、侧视。
{video_text}

完整权重、数据缓存、动作轨迹、原始日志和视频留在服务器 \u0060{output}\u0060。
源码、配置、训练/验证曲线、全部250回合数值记录、预检查和本报告同步GitHub。
所有下载与推送均由服务器直接完成。

\u0060\u0060\u0060bash
cd /home/hanjinwei/p1/so101_sim2real
.venv/bin/python scripts/run_p4.py --config configs/p4_cnn_dp.yaml
.venv/bin/python scripts/evaluate_diffusion_policy.py --checkpoint {best['checkpoint']} --output experiments/p4/review_best
\u0060\u0060\u0060

本阶段未加入记忆模块、Mamba（选择性状态空间网络）、DSRL（扩散策略强化学习）或域随机化。
P4结果提交负责人审查，后续阶段等待新任务。
"""
    (ROOT/"P4_REPORT.md").write_text(report)
    readme=ROOT/"README.md";text=readme.read_text()
    marker="## P4 CNN"
    if marker in text:text=text[:text.index(marker)]
    text=text.replace("P4 基线训练已获授权，当前进展见 P4_REPORT.md。","P4 已完成基线训练与闭环评测，结果见 P4_REPORT.md。")
    text=text.replace("P3 重采完成后等待审查，P4 策略训练尚未启动。","P3 已验收，P4 结果见下文。")
    text+=f"## P4 卷积扩散策略基线\n\n已完成250轮训练及五个节点各50回合评测。最佳第{best['epoch']}轮严格成功{best_summary['strict_successes']}/50（{best_summary['strict_success_rate']:.0%}）。模型采用官方双路残差视觉编码器和条件一维去噪网络，完整权重与视频留在服务器。\n\n详见 [P4_REPORT.md](P4_REPORT.md) 和 [results/p4/](results/p4/)。使用 configs/p4_cnn_dp.yaml 和 scripts/run_p4.py 可恢复原任务；已有分片不会重复评测。\n"
    readme.write_text(text)
    plan=ROOT/"task_plan.md";text=plan.read_text()
    text=text.replace("on 53000-53049 — in_progress","on 53000-53049 — complete")
    text=text.replace("P4_REPORT and lightweight publication — pending","P4_REPORT and lightweight publication — complete")
    plan.write_text(text)
    for name,addition in [
        ("findings.md",f"\n- P4 completed250 epochs and all250 fixed-seed evaluation episodes. Best epoch{best['epoch']} strict success{best_summary['strict_successes']}/50; grasp{best_summary['grasped_rate']:.1%}, lift{best_summary['lifted_rate']:.1%}. Peak training allocation{peak:.2f}GiB on one3090.\n"),
        ("progress.md",f"\n- P4 training/evaluation finished; all five checkpoints retained. Prepared losses, closed-loop curves, complete per-episode records, representative saved-action videos and P4_REPORT. Best epoch{best['epoch']}: {best_summary['strict_successes']}/50 strict successes. Large artifacts remain server-side; this final delivery publishes only lightweight evidence.\n")]:
        path=ROOT/name;path.write_text(path.read_text()+addition)
    if publish:
        subprocess.run(["git","add","--","P4_REPORT.md","README.md","task_plan.md","findings.md","progress.md","results/p4"],cwd=ROOT,check=True)
        subprocess.run(["git","commit","-m","results: complete P4 CNN diffusion training and closed-loop evaluation"],cwd=ROOT,check=True)
        subprocess.run(["git","push","origin","HEAD:main"],cwd=ROOT,check=True)
    print("P4_REPORT_AND_DELIVERY_COMPLETE",best["epoch"],best_summary["strict_successes"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=ROOT/"configs/p4_cnn_dp.yaml")
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    finalize(args.config,args.publish)
