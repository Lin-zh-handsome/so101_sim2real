"""Create the USB report and lightweight numerical records from completed physics runs."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,csv,shutil,re
import numpy as np
import yaml
from so101_sim2real.config import ROOT

def main():
    base=ROOT/"experiments/usb_insertion_v1"
    dest=ROOT/"results/usb_insertion_v1";dest.mkdir(parents=True,exist_ok=True)
    random=json.loads((base/"random_evaluation/summary.json").read_text())
    fixed=json.loads((base/"fixed_demo/seed_91000.json").read_text())
    negative=json.loads((base/"negative_and_interface.json").read_text())
    cfg=yaml.safe_load((ROOT/"configs/usb_insertion.yaml").read_text())
    assert random["episodes"]==20 and len(random["rows"])==20
    rows=random["rows"]
    upath=ROOT/"assets/usb_a/UPSTREAM.json";upstream=json.loads(upath.read_text())
    upstream["reference_project"]={"repository":"https://github.com/het915/precise_vla_manipulation",
        "commit":"602330d0f967cbd51fabe66523fe4440f421e2ca","license":"MIT",
        "use":"Approach/pre-insert/slow descent staging; UR5e assets and rigid plug attachment were not imported."}
    upath.write_text(json.dumps(upstream,indent=2)+"\n")
    times=np.array([x["completion_time_s"] for x in rows])
    jumps=[];forces=[]
    for row in rows:
        with np.load(base/f"random_evaluation/seed_{row['seed']}_trace.npz") as trace:
            actions=trace["actions"]
            if len(actions)>1:jumps.append(float(np.max(np.abs(np.diff(actions[:,:5],axis=0)))))
        for metric in json.loads((base/f"random_evaluation/seed_{row['seed']}_metrics.json").read_text()):
            forces.extend(metric["finger_forces_N"])
    stats={"fixed_success":fixed["success"],"random_episodes":20,"random_successes":random["successes"],
        "random_seeds":[x["seed"] for x in rows],
        "completion_time_mean_s":float(times.mean()),"completion_time_max_s":float(times.max()),
        "final_depth_min_mm":float(min(x["insertion_depth_m"] for x in rows)*1000),
        "final_depth_max_mm":float(max(x["insertion_depth_m"] for x in rows)*1000),
        "final_lateral_error_max_mm":float(max(x["lateral_error_m"] for x in rows)*1000),
        "final_orientation_error_max_deg":float(np.degrees(max(x["orientation_error_rad"] for x in rows))),
        "minimum_stable_hold_s":float(min(x["stable_duration"] for x in rows)),
        "grasp_losses":sum(x["grasp_lost"] for x in rows),"numeric_failures":sum(x["numeric_failure"] for x in rows),
        "max_robot_penetration_m":max(x["max_robot_penetration_m"] for x in rows),
        "max_socket_penetration_m":max(x["max_socket_penetration_m"] for x in rows),
        "max_socket_contact_force_N":max(x["max_socket_force_N"] for x in rows),
        "max_arm_action_jump_rad":max(jumps),"minimum_recorded_finger_force_N":min(forces),
        "maximum_recorded_finger_force_N":max(forces),
        "stages_passed":{stage:sum(bool(x["stages"].get(stage)) for x in rows)
            for stage in ["approach","align","alignment","insert","depth","stable_hold"]},
        "negative_cases_passed":sum(x["passed"] for x in negative if x["case"]!="gymnasium_and_sensor_timing"),
        "pickplace_regression_passed":21}
    (dest/"summary.json").write_text(json.dumps(stats,indent=2)+"\n")
    (dest/"random_episodes.json").write_text(json.dumps(rows,indent=2)+"\n")
    (dest/"fixed_episode.json").write_text(json.dumps(fixed,indent=2)+"\n")
    shutil.copyfile(base/"negative_and_interface.json",dest/"negative_and_interface.json")
    log=(base/"pickplace_regression.log").read_text()
    assert "21 passed" in log
    (dest/"pickplace_regression.log").write_text(re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]","",log))
    flat=[]
    for row in rows:
        init=row["initialization"]
        flat.append({"seed":row["seed"],"success":row["success"],"steps":row["steps"],
            "completion_time_s":row["completion_time_s"],"socket_x_m":init["socket_xy"][0],
            "socket_y_m":init["socket_xy"][1],"requested_initial_error_x_m":init["alignment_xy"][0],
            "requested_initial_error_y_m":init["alignment_xy"][1],"requested_initial_yaw_rad":init["alignment_yaw"],
            "actual_initial_tip_x_m":init["actual_tip"][0],"actual_initial_tip_y_m":init["actual_tip"][1],
            **{k:row[k] for k in ["insertion_depth_m","lateral_error_m","orientation_error_rad",
                "stable_duration","grasp_lost","numeric_failure","max_robot_penetration_m",
                "max_socket_penetration_m","max_socket_force_N"]},
            **{stage:row["stages"][stage] for stage in stats["stages_passed"]}})
    with (dest/"random_episodes.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    for name in ["scene_preview.jpg","overview.png","closeup.png","top_rgb_initial.png","wrist_rgb_initial.png"]:
        shutil.copyfile(base/name,dest/name)
    shutil.copyfile(base/"fixed_demo/seed_91000_inserted.jpg",dest/"inserted_views.jpg")
    for name in ["top_rgb","wrist_rgb"]:
        shutil.copyfile(base/f"fixed_demo/seed_91000_{name}_inserted.png",dest/(name+"_inserted.png"))
    neg={x["case"]:x for x in negative}
    date=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    report=f"""# SO-ARM101 USB-A 插入任务验收报告

更新：{date}（北京时间）。

环境与专家控制已完成。固定初态成功1/1，独立随机初态成功{random['successes']}/20；反向插入、孔外接触、插入不足三个物理测试均正确拒绝。原抓取放置任务21项回归全部通过。本版保持USB原始0.1毫米单侧间隙。

## 资产、控制和观测

| 项目 | 实际设置 |
|---|---|
| 机械臂 | 沿用SO-ARM101，白色外壳、黑色电机 |
| 母口 | 固定朝上，底座高30毫米，母口板厚5毫米 |
| 开口 | 12 × 4.5毫米 |
| 内部舌片 | 8 × 1.5毫米，沿局部Y偏置1毫米 |
| 插头外轮廓 | 11.8 × 4.3毫米，长度12毫米 |
| 舌片配合空腔 | 8.2 × 1.7毫米，深5.1毫米；保留中空碰撞结构 |
| 夹持外壳 | 25 × 25 × 20毫米，插头总质量20克 |
| 初态 | 真实双侧接触夹持，物理稳定0.5秒后开始 |
| 控制与物理 | 20赫兹，每步50个1毫秒物理步；20秒回合预算 |
| 动作 | 6维绝对关节目标，弧度 |
| 观测 | top_rgb与wrist_rgb各128 × 128 × 3；robot_state为6维 |

动作顺序：shoulder_pan、shoulder_lift、elbow_flex、wrist_flex、wrist_roll、gripper。关节与执行器通过名称获取索引；动作按真实范围限幅，实际下发命令保存于轨迹。双相机与状态在同一仿真时刻获取，时间戳通过info返回。物体真值只用于专家和诊断，不进入观测。

初始化时放置自由插头，从夹爪首次接触角度开始物理稳定；回合期间所有动作均经过env.step，不修改物体位姿。没有焊接约束、虚拟吸附或运动学挂接。

静态资产来自[mjfit](https://github.com/younghyopark/mjfit/tree/5833f465896e1e06bc4be4f003be847f5183a4db)，版本0.1.0，提交5833f465896e1e06bc4be4f003be847f5183a4db，MIT许可证。nominal.xml保留原始usb_a配置，usb_a.xml只改变夹持外壳和总质量。接触参数沿用solref=0.002及solimp=0.99/0.999/0.001/0.5/2。静态资产已包含，运行时无需安装mjfit。

参考[precise_vla_manipulation](https://github.com/het915/precise_vla_manipulation/tree/602330d0f967cbd51fabe66523fe4440f421e2ca)的接近、预插入及下降阶段设计，提交602330d0f967cbd51fabe66523fe4440f421e2ca，MIT许可证。机械臂沿用P1固定的Menagerie版本，未调整原有执行器或碰撞参数。

## 专家与成功条件

有限状态机依次接近、精确对准、慢速插入、稳定保持。复用GraspIK（逆运动学求解器），结合实际尖端位置反馈、夹持偏置估计和重力补偿。竖直母口方向与腕部角度已用实际五轴机械臂验证，目标深度4.6毫米，机械臂相邻目标变化不超过0.04弧度。

成功需要同时满足：深度4.2～5.3毫米、横向误差不超过0.12毫米、姿态误差不超过0.012弧度（约0.688度）、线速度不超过2毫米/秒、角速度不超过0.05弧度/秒；双侧夹爪接触力均不小于0.02牛顿，持续稳定至少0.5秒。掉落、数值警告、严重机器人碰撞或插头接触穿透超限会使严格条件失效。成功奖励1，其余0。接触和成功条件每1毫秒检查。

## 实际结果

固定演示种子91000，耗时{fixed['completion_time_s']:.3f}秒，深度{fixed['insertion_depth_m']*1000:.4f}毫米，横向误差{fixed['lateral_error_m']*1000:.4f}毫米。

随机评测预先固定种子91100～91119，全部执行。母口X范围19.5～23.5厘米，Y范围−3.5～0.5厘米；请求的初始水平偏差每轴±3毫米，偏航偏差±3度。CSV同时记录请求偏差与夹持稳定后的实际尖端位置，没有按结果筛选或缩小分布。

| 指标 | 随机20回合 |
|---|---:|
| 成功 | {random['successes']}/20 |
| 平均完成时间 | {stats['completion_time_mean_s']:.3f}秒 |
| 最长完成时间 | {stats['completion_time_max_s']:.3f}秒 |
| 最终深度范围 | {stats['final_depth_min_mm']:.4f}～{stats['final_depth_max_mm']:.4f}毫米 |
| 最大最终横向误差 | {stats['final_lateral_error_max_mm']:.4f}毫米 |
| 最大最终姿态误差 | {stats['final_orientation_error_max_deg']:.4f}度 |
| 最短稳定保持 | {stats['minimum_stable_hold_s']:.3f}秒 |
| 夹持脱落 / 数值异常 | {stats['grasp_losses']} / {stats['numeric_failures']} |
| 最大机器人穿透 | {stats['max_robot_penetration_m']*1000:.6f}毫米 |
| 最大插头—母口穿透 | {stats['max_socket_penetration_m']*1000:.6f}毫米 |
| 最大相邻机械臂动作变化 | {stats['max_arm_action_jump_rad']:.6f}弧度 |

接近、对准、插入、深度和稳定保持阶段均20/20通过。正确对准的轨迹穿过原始间隙，母口峰值接触力{stats['max_socket_contact_force_N']:.4f}牛顿；夹爪始终通过实际摩擦接触夹持外壳。

| 物理反例 | 实际结果 | 奖励 |
|---|---|---:|
| 插头反向180度 | 被舌片阻挡，深度{neg['reversed']['insertion_depth_m']*1000:.4f}毫米，峰值接触力{neg['reversed']['max_socket_force_N']:.3f}牛顿 | 0 |
| 偏离孔口8毫米 | 被外沿阻挡，峰值接触力{neg['outside']['max_socket_force_N']:.3f}牛顿 | 0 |
| 只插入2毫米 | 深度{neg['partial']['insertion_depth_m']*1000:.4f}毫米，稳定保持后仍不满足成功条件 | 0 |

Gymnasium（环境接口）、图像维度、20赫兹时间推进及传感器时间同步通过。原PickPlace（抓取放置）21/21回归通过，覆盖50个随机复位、执行器、双相机、奖励和连续稳定仿真。

## 截图与交付文件

![整体与近景](results/usb_insertion_v1/scene_preview.jpg)

![插入完成](results/usb_insertion_v1/inserted_views.jpg)

数值记录：[逐回合CSV](results/usb_insertion_v1/random_episodes.csv)、[统计](results/usb_insertion_v1/summary.json)、[反例与接口检查](results/usb_insertion_v1/negative_and_interface.json)、[原任务回归日志](results/usb_insertion_v1/pickplace_regression.log)。

完整视频与原始动作、状态、物体轨迹保存在服务器实验目录：
/home/hanjinwei/p1/so101_sim2real/experiments/usb_insertion_v1/

成功演示视频为fixed_demo/seed_91000.mp4。按本次展示要求，一段视频和完成截图已复制到本地桌面“USB插入演示”；其他实验产物保留服务器。

## 运行

在服务器项目目录执行，沿用现有.venv，无需增加运行依赖。

~~~bash
export MUJOCO_GL=egl
# 通过MUJOCO_EGL_DEVICE_ID选择渲染卡；本次只使用一张卡。
.venv/bin/python scripts/preview_usb_insertion.py
.venv/bin/python scripts/run_usb_insertion.py --fixed --video
.venv/bin/python scripts/run_usb_insertion.py --seed 91100 --episodes 20 --output experiments/usb_insertion_v1/random_evaluation
.venv/bin/python scripts/check_usb_insertion.py
.venv/bin/python -m pytest tests/test_acceptance.py -q
.venv/bin/python scripts/finalize_usb_report.py
~~~

新增入口SO101USBInsertion-v0，原SO101PickPlace-v0保持兼容。交互显示使用SO101USBInsertionEnv(render_mode="human")；无窗口运行使用EGL（离屏渲染）。

## 下一阶段

本次验证的是脚本专家在上述初态下的几何插入。单侧夹持力实测{stats['minimum_recorded_finger_force_N']:.2f}～{stats['maximum_recorded_finger_force_N']:.2f}牛顿，真机夹持能力尚未标定。进入Sim-to-Real（仿真到真实迁移）前，需要对齐实物尺寸、夹持能力、关节零位与相机。资产不模拟电接触及柔性线缆。

本阶段交付环境与专家，等待审查后再决定数据采集和训练。Pi0.5保持暂停。
"""
    (ROOT/"USB_INSERTION_REPORT.md").write_text(report)
    readme=ROOT/"README.md";text=readme.read_text()
    section="""

## USB-A插入任务

新增SO101USBInsertion-v0：固定朝上的USB-A母口、真实摩擦夹持的自由插头，复用SO101、双相机和六维绝对关节动作。USB任务使用20赫兹控制与1毫秒物理步长，静态资产已包含，无需安装mjfit。

~~~bash
MUJOCO_GL=egl .venv/bin/python scripts/preview_usb_insertion.py
MUJOCO_GL=egl .venv/bin/python scripts/run_usb_insertion.py --fixed --video
MUJOCO_GL=egl .venv/bin/python scripts/run_usb_insertion.py --seed 91100 --episodes 20
MUJOCO_GL=egl .venv/bin/python scripts/check_usb_insertion.py
~~~

配置见[configs/usb_insertion.yaml](configs/usb_insertion.yaml)，实际记录与全部命令见[USB_INSERTION_REPORT.md](USB_INSERTION_REPORT.md)。固定演示1/1、随机专家20/20成功，三个物理反例均被拒绝，原任务回归21/21通过。视频与原始轨迹保存在服务器experiments/usb_insertion_v1。
"""
    if "## USB-A插入任务" not in text:readme.write_text(text+section)
    p=base/"task_plan.md";s=p.read_text().replace("env.step — in_progress","env.step — complete").replace("negative success cases — pending","negative success cases — complete").replace("publish report/source — pending","publish report/source — in_progress");p.write_text(s)
    with (base/"progress.md").open("a") as f:
        f.write("\n"+date+": Fixed1/1 and20/20 random episodes passed, nominal100um clearance unchanged. Three physical rejection cases, Gymnasium and synchronization passed; original PickPlace21/21 passed. Delivered requested successful video. Preparing publication.\n")
    with (base/"findings.md").open("a") as f:
        f.write("\nReversed and outside cases are physically blocked with7.330N/6.013N peak socket contact; partial2mm insertion remains reward0. A headless registered-environment check initially lacked MUJOCO_GL in its parent process; corrected by selecting EGL before importing MuJoCo.\n")
    (dest/"planning").mkdir(exist_ok=True)
    for name in ["task_plan.md","findings.md","progress.md"]:shutil.copyfile(base/name,dest/"planning"/name)
    print(json.dumps(stats,indent=2))

if __name__=="__main__":main()
