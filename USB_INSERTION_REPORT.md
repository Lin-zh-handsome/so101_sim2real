# SO-ARM101 USB-A 插入任务验收报告

更新：2026-12-05 15:31（北京时间）。

环境与专家控制已完成。固定初态成功1/1，独立随机初态成功20/20；反向插入、孔外接触、插入不足三个物理测试均正确拒绝。原抓取放置任务21项回归全部通过。本版保持USB原始0.1毫米单侧间隙。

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

固定演示种子91000，耗时6.200秒，深度4.6099毫米，横向误差0.0012毫米。

随机评测预先固定种子91100～91119，全部执行。母口X范围19.5～23.5厘米，Y范围−3.5～0.5厘米；请求的初始水平偏差每轴±3毫米，偏航偏差±3度。CSV同时记录请求偏差与夹持稳定后的实际尖端位置，没有按结果筛选或缩小分布。

| 指标 | 随机20回合 |
|---|---:|
| 成功 | 20/20 |
| 平均完成时间 | 6.248秒 |
| 最长完成时间 | 6.350秒 |
| 最终深度范围 | 4.6055～4.6122毫米 |
| 最大最终横向误差 | 0.0027毫米 |
| 最大最终姿态误差 | 0.1376度 |
| 最短稳定保持 | 0.516秒 |
| 夹持脱落 / 数值异常 | 0 / 0 |
| 最大机器人穿透 | 0.000000毫米 |
| 最大插头—母口穿透 | 0.000000毫米 |
| 最大相邻机械臂动作变化 | 0.009248弧度 |

接近、对准、插入、深度和稳定保持阶段均20/20通过。正确对准的轨迹穿过原始间隙，母口峰值接触力0.0000牛顿；夹爪始终通过实际摩擦接触夹持外壳。

| 物理反例 | 实际结果 | 奖励 |
|---|---|---:|
| 插头反向180度 | 被舌片阻挡，深度0.0009毫米，峰值接触力7.330牛顿 | 0 |
| 偏离孔口8毫米 | 被外沿阻挡，峰值接触力6.013牛顿 | 0 |
| 只插入2毫米 | 深度2.0003毫米，稳定保持后仍不满足成功条件 | 0 |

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

本次验证的是脚本专家在上述初态下的几何插入。单侧夹持力实测37.00～40.68牛顿，真机夹持能力尚未标定。进入Sim-to-Real（仿真到真实迁移）前，需要对齐实物尺寸、夹持能力、关节零位与相机。资产不模拟电接触及柔性线缆。

本阶段交付环境与专家，等待审查后再决定数据采集和训练。Pi0.5保持暂停。
