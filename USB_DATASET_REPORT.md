# USB-P3 视觉观测检查与示教数据集报告

更新时间：2026-12-05 16:21（北京时间）。

已完成双相机改位与128/256原生分辨率比较、首周期夹持监测修复、10条试验轨迹及200条正式成功轨迹。正式划分为180条训练和20条验证；抽取10条保存动作回放均成功且状态一致。USB资产、0.1毫米单侧间隙、任务分布与专家控制律保持原设置。

## 视觉检查与冻结配置

使用5个独立探测种子99000～99004，在接近、对准、插入三个阶段保存同一组15个实际物理状态，比较6组相机方案的原生128与256图像。128图像只在对比图中放大展示；正式数据直接渲染256图像。

原固定相机视野中USB被机械臂挡住，提高分辨率本身不能恢复被遮挡区域。最终采用USB专用固定斜上视角及向外、向下偏置的腕部视角，双相机均256×256。配置为configs/usb_dataset_v1.yaml，冻结记录为configs/usb_camera_freeze.json，原PickPlace（抓取放置）相机配置未变。

| 方案 | 固定相机最少可见金属像素 | 固定相机最少母口边缘像素 | 腕部最少可见金属像素 | 腕部最少母口边缘像素 |
|---|---:|---:|---:|---:|
| 原128 | 0 | 0 | 11 | 563 |
| 原256 | 0 | 0 | 33 | 2274 |
| 新视角128 | 13 | 452 | 72 | 1279 |
| 新视角256（冻结） | 56 | 1847 | 307 | 5145 |

像素统计来自MuJoCo（物理仿真引擎）分割渲染，孔口可见比例来自射线遮挡诊断，仅用于检查，不写入策略输入。完整结果见[可见性记录](results/usb_p3_v1/visibility.csv)。接触装配时插头本身仍会遮住部分孔内结构；这里确认的是两路图像保留可用的相对位置线索，视觉策略的精度需在后续闭环中评估。

![原128观测](results/usb_p3_v1/gallery_legacy_128.jpg)

![最终256观测](results/usb_p3_v1/gallery_side_top_256.jpg)

固定相机位置为[0.27, -0.16, 0.16]米，视场角35度。腕部相机在夹爪坐标系位置为[0.004, 0.075, -0.08]米，视场角50度；相对上游光心位移约35毫米。真机需用对应支架与外参标定复现该视角。完整四元数保存在冻结配置及数据集manifest（清单）中。

## 监测与数据对齐

修复旧版_steps>0导致首个控制周期50个物理步未记录夹持丢失的问题。现在每个实际执行物理步均参加监测；诊断读取不会额外推进监测计数。实际首周期松爪测试在29毫秒记录到丢失，保持夹紧的对照测试未误报，两种情况均记录50个物理步。

沿用P3的EpisodeTrace（回合记录器）、DemonstrationWriter（示教写入器）、HDF5Demonstrations（读取器）、完整性检查和保存动作回放实现，通过USB任务适配器扩展。执行前缓存o_t，再执行a_t并追加o_(t+1)。动作保存实际限幅后data.ctrl指令，单位弧度，不使用下一时刻实测关节位置替代。

每条轨迹包含T+1个观测与T个动作，末观测保留。策略输入严格为top_rgb、wrist_rgb和6维robot_state。时间戳、插入深度、横向/姿态误差、接触力、物体位姿、专家阶段及逐物理步监测计数均为诊断元数据。

## 数据集与随机化

| 项目 | 实际结果 |
|---|---:|
| 正式轨迹 | 200 |
| 训练 / 验证 | 180 / 20 |
| 动作—状态样本 | 24,981 |
| 观测时刻 | 25,181 |
| 双相机图像总数 | 50,362 |
| 图像 | 两路256×256×3，uint8（无符号8位整数） |
| 文件大小 | 383.90 MB（十进制） |
| 采集尝试 / 失败 | 200 / 0 |
| 原生进程中断 | 0 |
| 轨迹控制步数 | 123～128，均值124.905 |
| 最终插入深度 | 4.6048～4.6123毫米 |
| 最大最终横向误差 | 0.0028毫米 |
| 最大最终姿态误差 | 0.1383度 |
| 母口接触峰值 | 0.000000牛顿 |
| 夹持丢失 / 数值异常 | 0 / 0 |

母口X为19.5～23.5厘米、Y为−3.5～0.5厘米；请求XY初始偏差每轴±3毫米，偏航偏差±3度，20赫兹采样。没有缩小范围或扩大间隙。物理夹持稳定后可能出现小幅接触位移，统计同时保留请求偏差和实际尖端偏差。

试验种子100000～100009；训练主种子101000～101179，验证主种子102000～102019，失败替补来自预先声明的各自独立保留池。实际采集种子逐条记录于清单。未来闭环测试103000～103099全部保留未使用。验收专家种子未复用，划分以完整回合为单位。

![母口位置、长度及偏航分布](results/usb_p3_v1/trajectory_and_coverage.png)

![初始偏差分布](results/usb_p3_v1/initial_alignment_distribution.png)

200条轨迹覆盖母口4×4网格中的16/16格。[动作分布](results/usb_p3_v1/action_distributions.png)、[状态分布](results/usb_p3_v1/state_distributions.png)与[统计](results/usb_p3_v1/statistics.json)已保存。归一化统计仅使用180条训练轨迹，见[训练集统计](results/usb_p3_v1/normalization_train_only.json)。

## 实际验收

试验10/10成功，10条全部通过完整性及保存动作回放后才启动正式采集。

正式数据完整性检查读取全部50,362张图像；维度、有限数值、时间戳、动作范围、终止信号、T/T+1关系及监测计数全部通过。执行前对齐检查和实际执行器命令检查各24,981次通过，没有常量损坏帧。

正式回放按固定随机数种子104000抽取9条训练、1条验证轨迹，使用保存的动作序列，不调用专家重新生成动作。

| 回放指标 | 实测 |
|---|---:|
| 成功 | 10/10 |
| 状态一致 | 10/10 |
| 最大关节状态误差 | 0弧度 |
| 最大插头位姿误差 | 0 |
| 最大时间戳误差 | 0秒 |
| 最大图像像素误差 | 1 |
| 奖励及终止信号 | 全部一致 |

原任务21项回归和首周期监测2项测试共23/23通过。原PickPlace的200条软反光数据仍通过完整性检查，保存动作抽检回放一致。测试、回放及采集均在服务器运行，使用一张卡渲染、两个短进程分批采集。

完整数值证据：[正式完整性](results/usb_p3_v1/formal_integrity.json)、[正式回放](results/usb_p3_v1/formal_replay.json)、[全部尝试](results/usb_p3_v1/attempts.csv)、[逐回合结果](results/usb_p3_v1/episode_results.csv)、[首周期测试](results/usb_p3_v1/first_cycle_monitoring.json)。

![正式轨迹阶段图像](results/usb_p3_v1/sample_episode_000000.png)

## 保存位置和运行

USB数据与PickPlace数据独立存储：

/home/hanjinwei/p1/so101_sim2real/datasets/usb_insertion/p3_v1/formal/demonstrations.hdf5

同目录保存完整manifest.json和采集尝试。试验数据在相邻pilot目录，分批原始文件在formal/shards。数据集保留服务器，源码、清单、统计和样本图上传GitHub。正式采集代码提交为7ff20baf4a46a2ec3b557a83a03a843e058f206d。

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
