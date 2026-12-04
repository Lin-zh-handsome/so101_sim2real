"""Export the wider task configuration, physical evidence and comparison plot."""
from pathlib import Path
import json, shutil, csv
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[1]

def main():
    experiment=ROOT/"experiments/task_distribution_v2"
    results=ROOT/"results/task_distribution_v2";results.mkdir(parents=True,exist_ok=True)
    old=yaml.safe_load((ROOT/"configs/p3_soft_gloss.yaml").read_text())
    new=yaml.safe_load((ROOT/"configs/task_wide_v2.yaml").read_text())
    summaries={}
    for stage in ["discovery","boundary","acceptance"]:
        destination=results/stage;destination.mkdir(exist_ok=True)
        for name in ["summary.json","episodes.csv"]:
            shutil.copyfile(experiment/stage/name,destination/name)
        shutil.copyfile(experiment/(stage+"_protocol.json"),destination/"protocol.json")
        summaries[stage]=json.loads((experiment/stage/"summary.json").read_text())
    if summaries["boundary"]["full_task_successes"]!=54 or summaries["acceptance"]["full_task_successes"]!=100:
        raise RuntimeError("Required full-task validation is not complete")
    rows=json.loads((experiment/"acceptance/episodes.json").read_text())
    discovery=json.loads((experiment/"discovery/episodes.json").read_text())
    boundary=json.loads((experiment/"boundary/episodes.json").read_text())
    for path in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=path).get_name();break
    plt.rcParams["axes.unicode_minus"]=False
    old_scene,new_scene=old["scene"],new["scene"]
    old_area=np.prod([np.ptp(old_scene["spawn_x"]),np.ptp(old_scene["spawn_y"])])*10000
    new_area=np.prod([np.ptp(new_scene["spawn_x"]),np.ptp(new_scene["spawn_y"])])*10000
    ratio=float(new_area/old_area)
    fig,axes=plt.subplots(1,2,figsize=(12,5.2))
    for ax in axes:
        for scene,color,label,style in [(old_scene,"#2870b5","原范围","--"),(new_scene,"#e58a20","扩大范围","-")]:
            x,y=np.asarray(scene["spawn_x"])*100,np.asarray(scene["spawn_y"])*100
            ax.add_patch(Rectangle((x[0],y[0]),np.ptp(x),np.ptp(y),fill=False,
                                  edgecolor=color,ls=style,lw=2,label=label))
        ax.add_patch(Circle(np.asarray(new_scene["target_xy"])*100,new_scene["target_radius"]*100,
                            facecolor="#69bd73",edgecolor="#27853b",alpha=.3,label="固定目标区"))
        ax.set(xlabel="X / 厘米",ylabel="Y / 厘米",xlim=(11,31),ylim=(-15,14))
        ax.set_aspect("equal");ax.grid(alpha=.18)
    xy=np.asarray([row["initial_cube_pose"][:2] for row in rows])*100
    yaw=[]
    for row in rows:
        w,x,y,z=row["initial_cube_pose"][3:]
        yaw.append(np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))))
    points=axes[0].scatter(xy[:,0],xy[:,1],c=yaw,cmap="twilight",vmin=-180,vmax=180,s=20)
    axes[0].set_title("独立100个随机初态：完整抓放100/100")
    axes[0].legend(loc="upper left",fontsize=8)
    fig.colorbar(points,ax=axes[0],fraction=.045,pad=.035,label="方块初始朝向 / 度")
    grouped={}
    for row in discovery:
        grouped.setdefault(tuple(row["case"]["cube_xy"]),[]).append(row)
    for position,cases in grouped.items():
        passed=sum(row["accepted"] for row in cases)
        x,y=np.asarray(position)*100
        axes[1].scatter([x],[y],s=80,c=["#20834c" if passed==len(cases) else "#c4413e"],
                        marker="o" if passed==len(cases) else "x")
        axes[1].annotate(f"{passed}/{len(cases)}",(x,y),xytext=(4,5),textcoords="offset points",fontsize=8)
    axes[1].set_title("范围探查：每点3个朝向的实际完整抓放")
    axes[1].legend(loc="upper left",fontsize=8)
    fig.suptitle(f"随机位置面积：{old_area:.1f} → {new_area:.1f}平方厘米（{ratio:.2f}倍）")
    fig.tight_layout()
    fig.savefig(results/"workspace_comparison.png",dpi=160);plt.close(fig)
    acc=summaries["acceptance"];bound=summaries["boundary"]
    source=json.loads((experiment/"acceptance_protocol.json").read_text())["frozen_code_commit"]
    report=f"""# 任务分布扩展：第二版验收报告

日期：2026-12-04（北京时间）

## 已完成的修改

新增独立环境配置 \u0060configs/task_wide_v2.yaml\u0060，扩大方块初始位置的均匀采样范围。
位置面积由{old_area:.1f}平方厘米扩大到{new_area:.1f}平方厘米，为原来的 **{ratio:.2f}倍**，包含完整原范围。

| 参数 | 原范围 | 新范围 |
|---|---|---|
| 方块X | 18～25厘米 | **17～27厘米** |
| 方块Y | -7～1.5厘米 | **-12～6厘米** |
| 方块朝向 | -180°～180°均匀采样 | 同一全角度范围 |
| 目标中心 | (20,9)厘米 | 固定 |
| 随机位置面积 | 59.5平方厘米 | 180.0平方厘米 |

机器人外壳白色、电机与方块黑色，使用已确认的适度反光光照。
顶视相机顺时针90°、腕部相机、两路128×128图像、20Hz控制、0.005秒物理步长和六维绝对关节动作沿用原配置。
本轮只扩展物块初始位置，机械臂固定初姿与目标位置保持原设定。

![新旧任务分布与物理验证](results/task_distribution_v2/workspace_comparison.png)

## 范围选择的物理依据

先在更大的候选区域X13～29厘米、Y-13～6厘米上执行5×5位置网格，每点测试3个不同方块朝向，共75个完整抓放尝试。
69个通过。X13厘米、Y约1.25厘米附近出现预抓取路径碰撞与初态双相机遮挡；X29厘米的部分负Y位置无法满足完整预抓取/抬升姿态。
这些失败及诊断全部保留在 \u0060results/task_distribution_v2/discovery/\u0060。

据此先确定最终矩形，再测试边界；随后冻结配置，执行独立随机验收。
最终范围没有使用依据学习策略成功率的筛选，也没有位置拒绝采样。

## 实际验收

| 项目 | 结果 |
|---|---:|
| 边界、边中点和中心：9位置×6非等价朝向 | **54/54完整抓放成功** |
| 冻结范围后的独立随机种子72000～72099 | **100/100完整抓放成功** |
| 不依赖专家阶段标签的物理判据 | **154/154通过** |
| 边界与随机初态至少一路相机可见 | **154/154** |
| 独立随机组顶视可见 / 腕部可见 | {acc['initial_top_visible_cases']} / {acc['initial_wrist_visible_cases']}，总数100 |
| 独立随机组平均 / 最长任务时间 | {acc['mean_success_time_s']:.3f} / {acc['max_success_time_s']:.3f}秒 |
| 边界组最长任务时间 | {bound['max_success_time_s']:.3f}秒 |
| 两组搬运脱落 / 数值异常 / 严重碰撞 | 0 / 0 / 0 |
| 独立随机组最大方块/桌面软接触穿透 | {acc['max_cube_table_penetration_m']*1000:.3f}毫米，小于原2毫米阈值 |

上述成功率是 **现有脚本专家** 的实际完整抓取、抬升、搬运、释放和稳定放置结果，用于验证任务可实现性；
它不是扩大范围后学习策略的成功率。位置扩大后的学习难度仍需后续训练评测确定。

全部实际专家动作通过 \u0060env.step\u0060（环境单步控制接口）执行。
专家策略、碰撞参数和成功阈值未调整。每条轨迹还通过独立物理监测，要求双侧真实夹持、至少20毫米抬升持续0.20秒、无搬运脱落及稳定释放。
环境原奖励接口仍保留，报告成功数采用额外严格判据，排除仅推动到目标区的情况。

相机可见性由原始128×128分辨率的几何分割渲染计算，要求至少一路有4个物块像素。
部分顶视位置会被机械臂遮挡，由腕部视图补充；没有改变相机位姿或使用图像后处理。

## 版本与使用

配置和验证脚本在独立随机验收前冻结，代码提交：

\u0060{source}\u0060

\u0060\u0060\u0060python
from so101_sim2real import SO101PickPlaceEnv

env = SO101PickPlaceEnv(config_path="configs/task_wide_v2.yaml")
obs, info = env.reset(seed=72000)
# 后续继续使用原有六维绝对关节位置动作与 env.step 接口。
env.close()
\u0060\u0060\u0060

复跑已冻结的独立协议时使用新的输出目录：

\u0060\u0060\u0060bash
cd /home/hanjinwei/p1/so101_sim2real
.venv/bin/python scripts/validate_workspace_distribution.py --config configs/task_wide_v2.yaml --protocol results/task_distribution_v2/acceptance/protocol.json --output experiments/task_distribution_v2/review_acceptance --workers 2
\u0060\u0060\u0060

原始逐回合物理记录与分片日志在服务器 \u0060experiments/task_distribution_v2/\u0060。
轻量逐回合CSV（逗号分隔表格）、协议、摘要和范围图在 \u0060results/task_distribution_v2/\u0060。
本轮验证与正在进行的P4基线共用GPU（图形处理器）1，仅使用一张卡。

原任务的180条基线及数据保留为对照。后续新版训练数据应通过新配置重新采集，重新拟合训练集归一化参数。
本轮完成环境分布修改与专家验收，尚未采集新版正式训练数据，也未启动新一轮策略训练或强化学习。
"""
    (ROOT/"TASK_DISTRIBUTION_V2_REPORT.md").write_text(report)
    plan=experiment/"task_plan.md";s=plan.read_text().replace("boundaries and RGB visibility — in_progress","boundaries and RGB visibility — complete")
    s=s.replace("per-episode evidence and report — pending","per-episode evidence and report — complete");plan.write_text(s)
    for name,addition in [
        ("findings.md",f"\n- Independent acceptance completed100/100 strict expert and phase-independent successes after freeze. All100 initial cubes visible in at least one camera; top{acc['initial_top_visible_cases']},wrist{acc['initial_wrist_visible_cases']}. Combined boundary/random154/154 successes, zero drops/numerics/severe collision. Expanded area{ratio:.4f}times, no learning-policy result asserted.\n"),
        ("progress.md","\n- Completed frozen wider configuration,54 boundary and100 independent random full episodes, physical/visibility validation and comparison figure. Prepared report and lightweight records for publication; earlier baseline and data remain reference artifacts. No new formal dataset or policy/RL training launched.\n")]:
        path=experiment/name;path.write_text(path.read_text()+addition)
    for name in ["task_plan.md","findings.md","progress.md"]:
        shutil.copyfile(experiment/name,results/name)
    readme=ROOT/"README.md";text=readme.read_text()
    section="## 扩展任务分布\n\n新版 configs/task_wide_v2.yaml 将方块随机位置扩展到X17～27厘米、Y-12～6厘米，面积为原来的3.03倍。边界54/54和独立随机100/100完整专家抓放通过，全部初态至少一路相机可见。见 [任务分布扩展报告](TASK_DISTRIBUTION_V2_REPORT.md)。新版正式数据采集与策略训练尚未启动。\n\n"
    if "## 扩展任务分布" not in text:
        marker="## P4 "
        text=text.replace(marker,section+marker,1) if marker in text else text+"\n"+section
        readme.write_text(text)
    print("WIDER_TASK_REPORT_READY",ratio,acc["full_task_successes"])

if __name__=="__main__":
    main()
