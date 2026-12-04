"""Run paired frozen-checkpoint robustness tests and publish lightweight evidence."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from datetime import datetime, timezone, timedelta
import argparse, csv, fcntl, json, os, shutil, subprocess, sys, threading, time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def atomic_json(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n");temp.replace(path)

def finalize(protocol,output,publish):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from finalize_p4 import record_trace
    results=ROOT/"results/robustness_ckpt250_v1";results.mkdir(parents=True,exist_ok=True)
    summaries=[];all_rows=[];rows_by_case={}
    for spec in protocol["scenarios"]:
        case_dir=output/spec["id"];summary=json.loads((case_dir/"summary.json").read_text())
        if summary["episodes"]!=50 or summary["seeds"]!=protocol["paired_seeds"]:
            raise RuntimeError("Each scenario requires the complete predeclared50-episode test")
        destination=results/spec["id"];destination.mkdir(exist_ok=True)
        for name in ["summary.json","episodes.csv"]:
            shutil.copyfile(case_dir/name,destination/name)
        summary.update(scenario_label=spec["label"])
        summaries.append(summary)
        with (case_dir/"episodes.csv").open() as stream:
            rows=list(csv.DictReader(stream))
        rows_by_case[spec["id"]]=rows
        all_rows.extend({"scenario_id":spec["id"],"scenario_label":spec["label"],**row} for row in rows)
    if len(all_rows)!=protocol["total_episodes"]:
        raise RuntimeError("Incomplete evaluation suite")
    shutil.copyfile(output/"protocol_snapshot.json",results/"protocol.json")
    (results/"summary.json").write_text(json.dumps(summaries,indent=2,ensure_ascii=False)+"\n")
    with (results/"all_episodes.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    for font_path in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                      "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]:
        if Path(font_path).exists():
            font_manager.fontManager.addfont(font_path)
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=font_path).get_name();break
    plt.rcParams["axes.unicode_minus"]=False
    fig,ax=plt.subplots(figsize=(10,6))
    values=[100*summary["strict_success_rate"] for summary in summaries]
    colors=["#416b99","#416b99","#d79632","#d79632","#4b9374","#4b9374","#b96772","#b96772","#8756a1"]
    bars=ax.barh(range(len(values)),values,color=colors)
    ax.set_yticks(range(len(values)),[spec["label"] for spec in protocol["scenarios"]])
    ax.invert_yaxis();ax.set(xlim=(0,115),xlabel="严格抓取放置成功率 / %",title="冻结第250轮策略：每组50个新初态")
    for bar,summary in zip(bars,summaries):
        ax.text(bar.get_width()+1,bar.get_y()+bar.get_height()/2,
                f"{summary['strict_successes']}/50 ({summary['strict_success_rate']:.0%})",va="center",fontsize=9)
    ax.grid(axis="x",alpha=.15);fig.tight_layout()
    fig.savefig(results/"strict_success_comparison.png",dpi=160);plt.close(fig)
    lookup={summary["scenario_id"]:summary for summary in summaries}
    failure_labels={"numerical_failure":"数值异常","severe_collision":"接触穿透超过阈值",
        "no_verified_grasp":"未形成稳定双侧夹持","no_verified_lift":"未完成真实抬升",
        "unintended_drop":"搬运脱落","place_release_or_stability_failed":"放置、释放或稳定未通过",
        "strict_physics_criteria_failed":"严格物理条件未通过"}
    failure_breakdown={}
    for spec in protocol["scenarios"]:
        counts=Counter(row["failure"] for row in rows_by_case[spec["id"]] if row["failure"])
        failure_breakdown[spec["id"]]={failure_labels.get(key,key):value for key,value in counts.items()}
    (results/"failure_breakdown.json").write_text(json.dumps(failure_breakdown,indent=2,ensure_ascii=False)+"\n")
    baseline_initial={}
    for row in rows_by_case["wide_control"]:
        with np.load(row["trace_file"]) as trace:
            baseline_initial[int(row["seed"])]=trace["initial_cube_pose"].copy()
    paired={}
    for spec in protocol["scenarios"]:
        if spec["id"]=="old_control":continue
        maximum=0.
        for row in rows_by_case[spec["id"]]:
            with np.load(row["trace_file"]) as trace:initial=trace["initial_cube_pose"]
            maximum=max(maximum,float(np.max(np.abs(initial[:2]-baseline_initial[int(row["seed"])][:2]))))
        paired[spec["id"]]={"max_settled_initial_xy_difference_m":maximum}
    (results/"paired_initial_states.json").write_text(json.dumps(paired,indent=2)+"\n")
    metadata=json.loads((Path(protocol["checkpoint"]).parents[1]/"run_metadata.json").read_text())
    config=metadata["config"];videos=[]
    selections=[]
    reference=next((row for row in rows_by_case["wide_control"] if row["strict_success"].lower()=="true"),None)
    if reference:selections.append(("wide_control",reference))
    for identifier in ["wide_combined","wide_red","wide_white","wide_dim","wide_mass_40g"]:
        failure=next((row for row in rows_by_case[identifier]
                      if row["strict_success"].lower()!="true" and row["numeric_failure"].lower()!="true"),None)
        if failure:selections.append((identifier,failure))
        if len(selections)>=3:break
    for identifier,row in selections:
        case=json.loads((ROOT/next(spec["config"] for spec in protocol["scenarios"] if spec["id"]==identifier)).read_text())
        directory=output/"videos"/identifier;directory.mkdir(parents=True,exist_ok=True)
        try:
            video=record_trace(row,{"environment_config":case["environment_config"]},config,directory)
            video.update(scenario_id=identifier,scenario_label=case["label"]);videos.append(video)
        except Exception as exc:
            videos.append({"scenario_id":identifier,"error":str(exc)})
            print("REPRESENTATIVE_VIDEO_EXPORT_FAILED",identifier,str(exc),flush=True)
    (results/"video_manifest.json").write_text(json.dumps(videos,indent=2,ensure_ascii=False)+"\n")
    primary=[];diagnostics=[]
    for spec in protocol["scenarios"]:
        summary=lookup[spec["id"]]
        primary.append(f"| {spec['label']} | {summary['strict_successes']}/50（{summary['strict_success_rate']:.0%}） | "
                       f"{summary['environment_success_rate']:.0%} | {summary['grasped_rate']:.0%} | "
                       f"{summary['lifted_rate']:.0%} | {summary['dropped_episodes']} |")
        diagnostics.append(f"| {spec['label']} | {summary['numeric_failures']} | "
                           f"{summary['robot_penetration_episodes']} | {summary['cube_table_penetration_episodes']} | "
                           f"{summary['inference_batch_latency_ms']['mean']:.1f} |")
    old,wide=lookup["old_control"],lookup["wide_control"]
    worst=min(summaries[2:8],key=lambda item:item["strict_success_rate"])
    gap=100*(wide["strict_success_rate"]-worst["strict_success_rate"])
    comparison=f"相对扩大范围基准{'下降' if gap>=0 else '上升'}{abs(gap):.0f}个百分点"
    video_text="\n".join(f"- {video.get('scenario_label',video['scenario_id'])}："
                           +(f"服务器文件 \u0060{video['path']}\u0060。" if "path" in video else f"视频导出未完成：{video['error']}。")
                           for video in videos) or "本轮没有可导出的有限状态代表轨迹。"
    timestamp=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    report=f"""# 已训练策略的分布外泛化测试

完成时间：{timestamp}（北京时间）

## 结论

直接使用已训练好的第250轮模型，共完成 **9组×50回合＝450回合** 仿真闭环测试，没有重新训练或微调。
原范围对照严格成功 **{old['strict_successes']}/50（{old['strict_success_rate']:.0%}）**；
扩大范围基准严格成功 **{wide['strict_successes']}/50（{wide['strict_success_rate']:.0%}）**。
单因素变化中观测成功率最低的是 **{worst['scenario_label']}，{worst['strict_successes']}/50（{worst['strict_success_rate']:.0%}）**，{comparison}。

| 测试条件 | 严格成功 | 环境奖励成功率 | 稳定夹持率 | 真实抬升率 | 脱落回合数 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(primary)}

![严格成功率比较](results/robustness_ckpt250_v1/strict_success_comparison.png)

## 固定模型与测试设计

模型检查点在测试前锁定为P4预选的最佳第250轮 EMA（指数移动平均）权重：

\u0060{protocol['checkpoint']}\u0060

保留模型自身的训练集归一化参数，两路图像和六维机器人状态输入；
执行原 DDPM（去噪扩散概率模型）100步采样，观测/预测/执行步长2/16/8。
没有调整网络权重、输入归一化、采样器或动作约定，没有根据这些测试结果重新挑选模型。

所有组使用新的相同种子85000～85049，与训练/验证及先前选模初态分离；53050～53099仍保留未使用。
扩大范围各组的初始位置和朝向采用相同采样；新旧范围对照用相同随机数映射到各自位置范围。
物块质量变化后落稳高度允许随接触动力学自然改变，落稳后的XY差异另见 \u0060paired_initial_states.json\u0060。

| 因素 | 原范围/扩大范围基准 | 测试变化 |
|---|---|---|
| 位置范围 | 原X18～25、Y-7～1.5厘米；新X17～27、Y-12～6厘米 | 分别独立对照 |
| 光照 | 已确认的柔和反光配置 | 各补光/主光强度乘0.6或1.4，光照方向固定 |
| 质量 | 20克 | 10克、40克，惯性由相同几何模型重新计算 |
| 颜色 | 黑色RGB（红绿蓝）[0.04,0.04,0.04] | 红色[0.8,0.04,0.04]、白色[0.9,0.9,0.9] |
| 组合变化 | 扩大范围基准 | 光照1.4倍、40克、白色物块 |

方块25毫米尺寸、摩擦、机器人、固定绿色目标、相机位姿、图像分辨率和20Hz仿真控制保持一致。
测试变化仅作用于环境，物体真值只用于诊断和判定，不进入策略网络。
各原生评测进程记录实际编译出的质量、惯性、颜色和灯光参数，详情见每组摘要的 \u0060runtime_environment\u0060。

## 物理判据与诊断

沿用P4独立于专家阶段的严格物理判据：双侧接触各至少0.02N持续0.10秒，
底面离桌至少20毫米且稳定夹持持续0.20秒，搬运不发生非预期脱落，目标区放置释放稳定0.5秒。
超过2毫米的机器人接触穿透或物块/桌面穿透会使严格成功判定失败。
因此同时保留环境原奖励结果，并把两类穿透分别统计。

| 测试条件 | 数值异常 | 机器人穿透超阈值 | 物块/桌面穿透超阈值 | 批量推理均值/毫秒 |
|---|---:|---:|---:|---:|
{chr(10).join(diagnostics)}

每组50回合，成功率以实际计数报告。两路批量评测共享一张3090，
每次通常同时推理8个环境；延迟包含预处理、完整去噪与实际共享设备等待。
这些是本组固定初态下的观测差异，测试过程中没有按表现调整场景参数。

## 文件与代表视频

源码、测试配置、每组50条及合并450条逐回合CSV（逗号分隔表格）、
失败分类、参数快照与结果图保存在GitHub的 \u0060results/robustness_ckpt250_v1/\u0060。
原始日志、低维动作/物体诊断轨迹和视频保存在服务器 \u0060{output}\u0060。

代表视频从真实闭环记录的动作回放生成，并再次核对机器人和物体状态：
{video_text}

\u0060\u0060\u0060bash
cd /home/hanjinwei/p1/so101_sim2real
.venv/bin/python scripts/run_checkpoint_robustness.py --gpu 1 --publish
\u0060\u0060\u0060

再次运行会复用已完成分片；修改测试参数时应使用新的协议和输出目录。
本轮仅评估冻结策略，没有开展强化学习或生成新的训练数据。
"""
    (ROOT/"ROBUSTNESS_REPORT.md").write_text(report)
    for name,addition in [
        ("findings.md",f"\n- Completed450 frozen-policy evaluation episodes. Old control{old['strict_successes']}/50; wider control{wide['strict_successes']}/50. Lowest observed single-factor score:{worst['scenario_id']} {worst['strict_successes']}/50. No fitting or checkpoint reselection.\n"),
        ("progress.md","\n- All9 conditions complete. Exported paired450-episode records, actual model parameters, strict-success figure, failure/collision diagnostics and server-side representative clips. Report prepared for GitHub publication.\n")]:
        path=output/name;path.write_text(path.read_text()+addition)
    plan=output/"task_plan.md";text=plan.read_text().replace("— in_progress","— complete").replace("— pending","— complete");plan.write_text(text)
    for name in ["task_plan.md","findings.md","progress.md"]:shutil.copyfile(output/name,results/name)
    if publish:
        subprocess.run(["git","add","--","ROBUSTNESS_REPORT.md","results/robustness_ckpt250_v1"],cwd=ROOT,check=True)
        subprocess.run(["git","commit","-m","results: publish frozen-policy robustness evaluation"],cwd=ROOT,check=True)
        subprocess.run(["git","push","origin","HEAD:main"],cwd=ROOT,check=True)
    return summaries

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--protocol",type=Path,default=ROOT/"configs/robustness_ckpt250_v1/protocol.json")
    parser.add_argument("--output",type=Path,default=ROOT/"experiments/robustness_ckpt250_v1")
    parser.add_argument("--gpu",type=int,default=1)
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args();output=args.output;output.mkdir(parents=True,exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),MUJOCO_GL="egl",
                      MUJOCO_EGL_DEVICE_ID=str(args.gpu),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    with (output/"pipeline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=json.loads(args.protocol.read_text())
        source=json.loads((output/"protocol_snapshot.json").read_text()) if (output/"protocol_snapshot.json").exists() else protocol.copy()
        source["pipeline_code_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
        source["physical_gpu_index"]=args.gpu;atomic_json(output/"protocol_snapshot.json",source)
        state={"state":"running","checkpoint":protocol["checkpoint"],"total_episodes":450,
               "started_unix":time.time(),"scenarios":{}}
        state_lock=threading.Lock()
        def update(identifier,status,summary=None):
            with state_lock:
                state["scenarios"][identifier]={"state":status}
                if summary is not None:
                    state["scenarios"][identifier].update(strict_successes=summary["strict_successes"],episodes=summary["episodes"])
                atomic_json(output/"status.json",state)
        def run_case(spec):
            directory=output/spec["id"];directory.mkdir(exist_ok=True)
            update(spec["id"],"running")
            # Adopt a bootstrap evaluator by waiting on its existing task lock, without polling.
            with (directory/"evaluation.lock").open("a") as existing:
                fcntl.flock(existing,fcntl.LOCK_EX)
                ready=(directory/"summary.json").exists()
            if not ready:
                with (directory/"manager.log").open("a") as log:
                    command=[sys.executable,"-u",str(ROOT/"scripts/evaluate_diffusion_policy.py"),
                             "--checkpoint",protocol["checkpoint"],"--output",str(directory),
                             "--scenario-config",str(ROOT/spec["config"])]
                    print("SCENARIO_STARTED",spec["id"],flush=True)
                    code=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
                if code:
                    update(spec["id"],"failed");raise RuntimeError(f"{spec['id']} evaluation failed: code{code}")
            summary=json.loads((directory/"summary.json").read_text())
            update(spec["id"],"complete",summary)
            print("SCENARIO_COMPLETE",spec["id"],summary["strict_successes"],summary["episodes"],flush=True)
            return summary
        try:
            with ThreadPoolExecutor(max_workers=protocol["parallel_scenarios"]) as pool:
                futures=[pool.submit(run_case,spec) for spec in protocol["scenarios"]]
                for future in as_completed(futures):future.result()
            finalize(source,output,args.publish)
            state["state"]="complete";state["ended_unix"]=time.time()
            atomic_json(output/"status.json",state)
            print("FROZEN_CHECKPOINT_ROBUSTNESS_COMPLETE",flush=True)
        except Exception as exc:
            state["state"]="failed";state["error"]=str(exc);atomic_json(output/"status.json",state)
            print("ROBUSTNESS_PIPELINE_FAILED",str(exc),flush=True);raise

if __name__=="__main__":
    main()
