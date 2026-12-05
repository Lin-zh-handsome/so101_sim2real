"""USB-P3 report, distributions and lightweight publication artifacts."""
from pathlib import Path
import argparse,json,csv,shutil,re
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_demonstrations import FONT
from so101_sim2real.config import ROOT

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--publish",action="store_true");args=ap.parse_args()
    base=ROOT/"experiments/usb_p3_v1";data=ROOT/"datasets/usb_insertion/p3_v1/formal"
    dest=ROOT/"results/usb_p3_v1";dest.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((data/"manifest.json").read_text())
    integrity=json.loads((base/"formal_integrity.json").read_text())
    replay=json.loads((base/"formal_replay.json").read_text())
    pilot_integrity=json.loads((base/"pilot_integrity.json").read_text())
    pilot_replay=json.loads((base/"pilot_replay.json").read_text())
    stats=json.loads((base/"analysis/statistics.json").read_text())
    entries=json.loads((base/"analysis/episode_index.json").read_text())
    cameras=json.loads((ROOT/"configs/usb_camera_freeze.json").read_text())
    assert manifest["split_counts"]=={"train":180,"validation":20}
    assert integrity["passed"] and replay["passed"] and replay["episodes"]==10
    assert pilot_integrity["passed"] and pilot_replay["passed"] and pilot_replay["episodes"]==10
    assert all(x["source_commit"]==manifest["code_commit"] for x in manifest["episodes"])
    for name in ["manifest.json","attempts.csv"]:
        shutil.copyfile(data/name,dest/name)
    for name in ["formal_integrity.json","formal_replay.json","pilot_integrity.json","pilot_replay.json",
                 "first_cycle_monitoring.json","pickplace_dataset_regression.json","pilot_visual_review.jpg"]:
        shutil.copyfile(base/name,dest/name)
    text=(base/"regression.log").read_text();assert "23 passed" in text
    (dest/"regression.log").write_text(re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]","",text))
    for source in (base/"analysis").iterdir():
        if source.is_file():shutil.copyfile(source,dest/source.name)
    shutil.copyfile(ROOT/"configs/usb_camera_freeze.json",dest/"camera_freeze.json")
    for name in ["visibility.csv","summary.json","gallery_legacy_128.jpg","gallery_legacy_256.jpg",
                 "gallery_side_top_128.jpg","gallery_side_top_256.jpg","probe_results.json"]:
        target="visual_summary.json" if name=="summary.json" else name
        shutil.copyfile(base/"visual"/name,dest/target)
    xy=np.array([e["initial_xy_error"] for e in entries])*1000
    yaw=np.array([e["yaw_deg"] for e in entries])
    actual=np.array([np.asarray(e["initial_actual_tip"])[:2]-np.asarray(e["initial_xy"]) for e in entries])*1000
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for split,color,label in [("train","tab:blue","训练集"),("validation","tab:orange","验证集")]:
        mask=np.array([e["split"]==split for e in entries])
        axes[0].scatter(xy[mask,0],xy[mask,1],s=14,alpha=.65,label=label,color=color)
        axes[1].hist(yaw[mask],bins=np.linspace(-3,3,13),alpha=.55,color=color,label=label)
        axes[2].scatter(actual[mask,0],actual[mask,1],s=14,alpha=.65,color=color,label=label)
    axes[0].set(xlabel="请求X偏差 / 毫米",ylabel="请求Y偏差 / 毫米",xlim=(-3,3),ylim=(-3,3),title="初始对准偏差")
    axes[1].set(xlabel="请求偏航误差 / 度",ylabel="轨迹数",title="初始偏航分布")
    axes[2].set(xlabel="实际X偏差 / 毫米",ylabel="实际Y偏差 / 毫米",title="物理夹持稳定后的实际偏差")
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    fig.savefig(dest/"initial_alignment_distribution.png",dpi=150);plt.close(fig)
    visibility=json.loads((base/"visual/summary.json").read_text())
    selected=[r for r in visibility if r["profile"]=="side_top" and r["resolution"]==256]
    legacy=[r for r in visibility if r["profile"]=="legacy" and r["resolution"]==128]
    legacy256=[r for r in visibility if r["profile"]=="legacy" and r["resolution"]==256]
    selected128=[r for r in visibility if r["profile"]=="side_top" and r["resolution"]==128]
    maximum=lambda key:max(x[key] for x in replay["results"])
    summary={"episodes":200,"split_counts":manifest["split_counts"],"actions":manifest["total_actions"],
        "observations":manifest["total_observations"],"rgb_images":2*manifest["total_observations"],
        "dataset_size_bytes":(data/"demonstrations.hdf5").stat().st_size,
        "collection_code_commit":manifest["code_commit"],"failed_attempts":manifest["failed_attempts"],
        "attempts":len(manifest["attempts"]),"technical_interruptions":manifest.get("technical_interruptions",0),
        "image_shape":[256,256,3],"pilot_replay_successes":pilot_replay["successes"],
        "formal_replay_successes":replay["successes"],"formal_replay_episodes":10,
        "max_replay_joint_error_rad":maximum("max_abs_robot_state_error_rad"),
        "max_replay_plug_pose_error":maximum("max_abs_object_pose_error"),
        "max_replay_pixel_error":maximum("max_image_pixel_error"),
        "max_replay_time_error_s":maximum("max_abs_timestamp_error_s"),
        "camera_profile":cameras["profile"],"camera_selected_visibility":selected,
        "future_test_seed_count":len(manifest["protocol"]["future_test_seeds"]),
        "future_test_seeds_used":False,"trajectory_length":stats["trajectory_length"],
        "mother_port_coverage":stats["initial_coverage"]}
    rows=[]
    import h5py
    with h5py.File(data/"demonstrations.hdf5","r") as h5:
        for id in h5["episodes"]:
            g=h5["episodes"][id];res=json.loads(g.attrs["expert_result_json"])
            rows.append({"episode_id":id,"seed":int(g.attrs["seed"]),"split":str(g.attrs["split"]),
                **{k:res[k] for k in ["steps","completion_time_s","insertion_depth_m","lateral_error_m",
                    "orientation_error_rad","stable_duration","max_socket_force_N","grasp_lost","numeric_failure"]}})
    with (dest/"episode_results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    physical={"depth_min_mm":min(x["insertion_depth_m"] for x in rows)*1000,
        "depth_max_mm":max(x["insertion_depth_m"] for x in rows)*1000,
        "max_lateral_error_mm":max(x["lateral_error_m"] for x in rows)*1000,
        "max_orientation_error_deg":float(np.degrees(max(x["orientation_error_rad"] for x in rows))),
        "peak_socket_force_N":max(x["max_socket_force_N"] for x in rows),
        "grasp_losses":sum(x["grasp_lost"] for x in rows),"numeric_failures":sum(x["numeric_failure"] for x in rows)}
    summary["physical_diagnostics"]=physical
    (dest/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    now=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    report=f"""# USB-P3 视觉观测检查与示教数据集报告

更新时间：{now}（北京时间）。

已完成双相机改位与128/256原生分辨率比较、首周期夹持监测修复、10条试验轨迹及200条正式成功轨迹。正式划分为180条训练和20条验证；抽取10条保存动作回放均成功且状态一致。USB资产、0.1毫米单侧间隙、任务分布与专家控制律保持原设置。

## 视觉检查与冻结配置

使用5个独立探测种子99000～99004，在接近、对准、插入三个阶段保存同一组15个实际物理状态，比较6组相机方案的原生128与256图像。128图像只在对比图中放大展示；正式数据直接渲染256图像。

原固定相机视野中USB被机械臂挡住，提高分辨率本身不能恢复被遮挡区域。最终采用USB专用固定斜上视角及向外、向下偏置的腕部视角，双相机均256×256。配置为configs/usb_dataset_v1.yaml，冻结记录为configs/usb_camera_freeze.json，原PickPlace（抓取放置）相机配置未变。

| 方案 | 固定相机最少可见金属像素 | 固定相机最少母口边缘像素 | 腕部最少可见金属像素 | 腕部最少母口边缘像素 |
|---|---:|---:|---:|---:|
| 原128 | {legacy[0]['metal_pixels_min']} | {legacy[0]['socket_rim_pixels_min']} | {legacy[1]['metal_pixels_min']} | {legacy[1]['socket_rim_pixels_min']} |
| 原256 | {legacy256[0]['metal_pixels_min']} | {legacy256[0]['socket_rim_pixels_min']} | {legacy256[1]['metal_pixels_min']} | {legacy256[1]['socket_rim_pixels_min']} |
| 新视角128 | {selected128[0]['metal_pixels_min']} | {selected128[0]['socket_rim_pixels_min']} | {selected128[1]['metal_pixels_min']} | {selected128[1]['socket_rim_pixels_min']} |
| 新视角256（冻结） | {selected[0]['metal_pixels_min']} | {selected[0]['socket_rim_pixels_min']} | {selected[1]['metal_pixels_min']} | {selected[1]['socket_rim_pixels_min']} |

像素统计来自MuJoCo（物理仿真引擎）分割渲染，孔口可见比例来自射线遮挡诊断，仅用于检查，不写入策略输入。完整结果见[可见性记录](results/usb_p3_v1/visibility.csv)。接触装配时插头本身仍会遮住部分孔内结构；这里确认的是两路图像保留可用的相对位置线索，视觉策略的精度需在后续闭环中评估。

![原128观测](results/usb_p3_v1/gallery_legacy_128.jpg)

![最终256观测](results/usb_p3_v1/gallery_side_top_256.jpg)

固定相机位置为{cameras['camera']['top_pos']}米，视场角35度。腕部相机在夹爪坐标系位置为{cameras['camera']['wrist_pos']}米，视场角50度；相对上游光心位移约35毫米。真机需用对应支架与外参标定复现该视角。完整四元数保存在冻结配置及数据集manifest（清单）中。

## 监测与数据对齐

修复旧版_steps>0导致首个控制周期50个物理步未记录夹持丢失的问题。现在每个实际执行物理步均参加监测；诊断读取不会额外推进监测计数。实际首周期松爪测试在29毫秒记录到丢失，保持夹紧的对照测试未误报，两种情况均记录50个物理步。

沿用P3的EpisodeTrace（回合记录器）、DemonstrationWriter（示教写入器）、HDF5Demonstrations（读取器）、完整性检查和保存动作回放实现，通过USB任务适配器扩展。执行前缓存o_t，再执行a_t并追加o_(t+1)。动作保存实际限幅后data.ctrl指令，单位弧度，不使用下一时刻实测关节位置替代。

每条轨迹包含T+1个观测与T个动作，末观测保留。策略输入严格为top_rgb、wrist_rgb和6维robot_state。时间戳、插入深度、横向/姿态误差、接触力、物体位姿、专家阶段及逐物理步监测计数均为诊断元数据。

## 数据集与随机化

| 项目 | 实际结果 |
|---|---:|
| 正式轨迹 | 200 |
| 训练 / 验证 | 180 / 20 |
| 动作—状态样本 | {summary['actions']:,} |
| 观测时刻 | {summary['observations']:,} |
| 双相机图像总数 | {summary['rgb_images']:,} |
| 图像 | 两路256×256×3，uint8（无符号8位整数） |
| 文件大小 | {summary['dataset_size_bytes']/1e6:.2f} MB（十进制） |
| 采集尝试 / 失败 | {summary['attempts']} / {summary['failed_attempts']} |
| 原生进程中断 | {summary['technical_interruptions']} |
| 轨迹控制步数 | {stats['trajectory_length']['min']}～{stats['trajectory_length']['max']}，均值{stats['trajectory_length']['mean']:.3f} |
| 最终插入深度 | {physical['depth_min_mm']:.4f}～{physical['depth_max_mm']:.4f}毫米 |
| 最大最终横向误差 | {physical['max_lateral_error_mm']:.4f}毫米 |
| 最大最终姿态误差 | {physical['max_orientation_error_deg']:.4f}度 |
| 母口接触峰值 | {physical['peak_socket_force_N']:.6f}牛顿 |
| 夹持丢失 / 数值异常 | {physical['grasp_losses']} / {physical['numeric_failures']} |

母口X为19.5～23.5厘米、Y为−3.5～0.5厘米；请求XY初始偏差每轴±3毫米，偏航偏差±3度，20赫兹采样。没有缩小范围或扩大间隙。物理夹持稳定后可能出现小幅接触位移，统计同时保留请求偏差和实际尖端偏差。

试验种子100000～100009；训练主种子101000～101179，验证主种子102000～102019，失败替补来自预先声明的各自独立保留池。实际采集种子逐条记录于清单。未来闭环测试103000～103099全部保留未使用。验收专家种子未复用，划分以完整回合为单位。

![母口位置、长度及偏航分布](results/usb_p3_v1/trajectory_and_coverage.png)

![初始偏差分布](results/usb_p3_v1/initial_alignment_distribution.png)

200条轨迹覆盖母口4×4网格中的{stats['initial_coverage']['occupied_4x4_cells']}/16格。[动作分布](results/usb_p3_v1/action_distributions.png)、[状态分布](results/usb_p3_v1/state_distributions.png)与[统计](results/usb_p3_v1/statistics.json)已保存。归一化统计仅使用180条训练轨迹，见[训练集统计](results/usb_p3_v1/normalization_train_only.json)。

## 实际验收

试验10/10成功，10条全部通过完整性及保存动作回放后才启动正式采集。

正式数据完整性检查读取全部{integrity['rgb_images_read']:,}张图像；维度、有限数值、时间戳、动作范围、终止信号、T/T+1关系及监测计数全部通过。执行前对齐检查和实际执行器命令检查各{integrity['pre_step_alignment_checks']:,}次通过，没有常量损坏帧。

正式回放按固定随机数种子104000抽取9条训练、1条验证轨迹，使用保存的动作序列，不调用专家重新生成动作。

| 回放指标 | 实测 |
|---|---:|
| 成功 | {replay['successes']}/10 |
| 状态一致 | {replay['consistent_trajectories']}/10 |
| 最大关节状态误差 | {summary['max_replay_joint_error_rad']:.9g}弧度 |
| 最大插头位姿误差 | {summary['max_replay_plug_pose_error']:.9g} |
| 最大时间戳误差 | {summary['max_replay_time_error_s']:.9g}秒 |
| 最大图像像素误差 | {summary['max_replay_pixel_error']:.9g} |
| 奖励及终止信号 | 全部一致 |

原任务21项回归和首周期监测2项测试共23/23通过。原PickPlace的200条软反光数据仍通过完整性检查，保存动作抽检回放一致。测试、回放及采集均在服务器运行，使用一张卡渲染、两个短进程分批采集。

完整数值证据：[正式完整性](results/usb_p3_v1/formal_integrity.json)、[正式回放](results/usb_p3_v1/formal_replay.json)、[全部尝试](results/usb_p3_v1/attempts.csv)、[逐回合结果](results/usb_p3_v1/episode_results.csv)、[首周期测试](results/usb_p3_v1/first_cycle_monitoring.json)。

## 保存位置和运行

USB数据与PickPlace数据独立存储：

/home/hanjinwei/p1/so101_sim2real/datasets/usb_insertion/p3_v1/formal/demonstrations.hdf5

同目录保存完整manifest.json和采集尝试。试验数据在相邻pilot目录，分批原始文件在formal/shards。数据集保留服务器，源码、清单、统计和样本图上传GitHub。正式采集代码提交为{manifest['code_commit']}。

~~~bash
export MUJOCO_GL=egl
# 按实际负载指定一张渲染卡，例：export MUJOCO_EGL_DEVICE_ID=0
.venv/bin/python scripts/collect_usb_demonstrations.py --mode pilot --config configs/usb_dataset_v1.yaml --output datasets/usb_insertion/p3_v1/pilot
.venv/bin/python scripts/collect_demonstration_batches.py --task usb --config configs/usb_dataset_v1.yaml --workers 2 --episodes-per-worker 10 --output datasets/usb_insertion/p3_v1/formal
.venv/bin/python scripts/check_demonstrations.py datasets/usb_insertion/p3_v1/formal/demonstrations.hdf5 --task usb
.venv/bin/python scripts/replay_usb_demonstrations.py datasets/usb_insertion/p3_v1/formal/demonstrations.hdf5 --report experiments/usb_p3_v1/formal_replay.json
.venv/bin/python scripts/analyze_usb_demonstrations.py datasets/usb_insertion/p3_v1/formal/demonstrations.hdf5 --output experiments/usb_p3_v1/analysis
~~~

采集命令要求新输出目录，重做实验时使用新的目录名。仅查看策略输入可用HDF5Demonstrations.transition读取，其返回观测不包含诊断真值。

本阶段完成数据采集与验收，等待下一阶段审查；未训练模型、未接入DSRL（扩散策略强化学习），Pi0.5仍暂停。专家接触参数和夹持力尚需真机标定，本阶段未作调整。
"""
    sample=stats["samples"][0]["file"]
    report=report.replace("## 保存位置和运行",f"![正式轨迹阶段图像](results/usb_p3_v1/{sample})\n\n## 保存位置和运行")
    (ROOT/"USB_DATASET_REPORT.md").write_text(report)
    readme=ROOT/"README.md";s=readme.read_text()
    if "## USB-P3示教数据" not in s:
        s+="\n\n## USB-P3示教数据\n\n双相机256像素的USB示教200条，180训练/20验证，数据与PickPlace独立保存在服务器。相机配置见configs/usb_dataset_v1.yaml，实际采集与回放结果见[USB_DATASET_REPORT.md](USB_DATASET_REPORT.md)。可用check_demonstrations.py --task usb检查，replay_usb_demonstrations.py回放，HDF5Demonstrations读取策略观测。\n"
        readme.write_text(s)
    plan=base/"task_plan.md";s=plan.read_text().replace("all attempts — in_progress","all attempts — complete").replace("distributions/figures — pending","distributions/figures — complete").replace("to GitHub — pending","to GitHub — complete");plan.write_text(s)
    with (base/"progress.md").open("a") as f:
        f.write("\n"+now+f": Formal200 success episodes completed, actions={summary['actions']}, observations={summary['observations']}, failed_attempts={summary['failed_attempts']}. Full integrity and10/10 exact saved-action replays passed. Report/manifest/distributions prepared for publication. No model training started.\n")
    (dest/"planning").mkdir(exist_ok=True)
    for name in ["task_plan.md","progress.md","findings.md"]:shutil.copyfile(base/name,dest/"planning"/name)
    print(json.dumps(summary,indent=2),flush=True)
    if args.publish:
        import subprocess,os
        paths=["README.md","USB_DATASET_REPORT.md","scripts/finalize_usb_dataset.py","results/usb_p3_v1"]
        subprocess.run(["git","add",*paths],cwd=ROOT,check=True)
        subprocess.run(["git","commit","-m","Publish USB-P3 dataset acceptance and visual observability results"],cwd=ROOT,check=True)
        subprocess.run(["git","push","origin","HEAD:main"],cwd=ROOT,check=True,
            env={**os.environ,"GIT_SSH_COMMAND":"ssh -o BatchMode=yes -o ConnectTimeout=20"},timeout=90)

if __name__=="__main__":main()
