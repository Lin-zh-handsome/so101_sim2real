# so101_sim2real · 仿真环境、专家与示教数据

SO-ARM101 Follower（从臂）的 MuJoCo 桌面抓取放置环境，用于后续模仿学习、强化学习和仿真到真机迁移。P1 搭建并验证环境，P2 提供经过独立 100 初态验收的脚本专家，P3 已完成 200 条成功示教数据。P4 已完成基线训练与闭环评测，结果见 P4_REPORT.md。

## 场景与接口

- MuJoCo Menagerie 官方 robotstudio_so101 MJCF（模型描述），保留上游关节执行器、碰撞和接触参数及腕部相机。
- 机械臂外壳为白色，电机与方块为黑色；顶视画面相对 P1 初版顺时针旋转 90°，通过 `camera.top_quat` 配置。
- 黑色方块边长 25 mm；固定绿色圆形目标区；随机生成范围与固定初始关节姿态见 `configs/p1.yaml`。
- 20 Hz 控制，0.005 s 物理步长，每次 `step` 执行 10 个物理步。
- 动作：6 维绝对关节位置，单位为弧度，顺序为 `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`。
- 动作范围取关节范围与执行器控制范围的交集；索引全部按名称取得。超出范围的有限动作会裁剪，并返回 `info["action_clipped"]`。
- 观测仅含 `top_rgb`、`wrist_rgb` 两幅 RGB（红绿蓝）图像和 `robot_state` 六维关节位置。图像默认 128×128×3，uint8（8 位无符号整数）；关节状态为 float32（32 位浮点数）。
- 三项观测不推进仿真，均读取同一物理状态；时间戳在 `info["sim_time"]` 和 `info["observation_timestamps"]` 中，单位为秒，复位完成后从 0 开始。
- 物体真值不进入策略观测；仅诊断接口 `env.diagnostics()` 提供物体位姿与速度。
- 成功时奖励为 1 并终止，否则为 0；达到最大控制步数时截断。默认最长 400 步，即 20 秒。

成功要求方块的全部角点位于目标圆内、与桌面接触且高度正常、夹爪达到释放开度且机器人不再接触方块、线速度和角速度均低于阈值，并在每个物理步连续满足 0.5 秒。条件中断后稳定计时清零。

## 服务器安装

开发目录：`/home/hanjinwei/p1/so101_sim2real`。本项目使用独立虚拟环境，不修改其他实验工程。

```bash
cd /home/hanjinwei/p1/so101_sim2real
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[test]"
```

若系统 Python 缺少 ensurepip（虚拟环境自举组件），可用已有 Conda Python 创建环境，本服务器实际使用：

```bash
/home/hanjinwei/miniconda3/bin/python -m venv --copies .venv
.venv/bin/python -m pip install -e ".[test]"
```

仓库内包含已固定版本的模型及网格资源，无须克隆整个 Menagerie。来源与许可证见 `vendor/UPSTREAM.json`、`THIRD_PARTY_NOTICES.md` 和上游 `LICENSE`。

## 无窗口运行与验收

服务器已具备 EGL（无窗口图形上下文）与 OSMesa（软件渲染）系统库。下面的脚本在启动时选择一张空闲显卡渲染，不进行训练；如果显卡忙则使用软件渲染。也可通过 `MUJOCO_EGL_DEVICE_ID` 显式指定渲染卡。

```bash
.venv/bin/python scripts/run_acceptance.py
.venv/bin/python scripts/demo.py
.venv/bin/python scripts/plot_workspace.py
```

验收记录位于 `artifacts/acceptance/`，包含逐项测试日志、机器可读测试结果和 50 个随机场景的物理可达性测量。视频位于 `artifacts/demo/joint_motion_and_gripper.mp4`，双相机截图位于同目录，工作空间图为 `artifacts/workspace.png`。所有运行产物保留在服务器，不纳入 Git 仓库。

本机连接显示器或已配置图形会话时，可使用 `scripts/demo.py --human` 打开 MuJoCo 交互窗口。

## Python 使用示例

```python
import os
os.environ["MUJOCO_GL"] = "egl"
import gymnasium as gym
import so101_sim2real

env = gym.make("SO101PickPlace-v0", render_mode="rgb_array")
obs, info = env.reset(seed=42)
action = obs["robot_state"].copy()
obs, reward, terminated, truncated, info = env.step(action)
frame = env.render()
env.close()
```

可通过 YAML（配置文件）修改图像尺寸、初始姿态、工作空间、相机和成功阈值，也可在构造时传入：

```python
env = so101_sim2real.SO101PickPlaceEnv(
    overrides={"image": {"width": 320, "height": 240}}
)
```

`reset(options={"cube_xy": [x,y], "cube_yaw": yaw})` 可固定验证区内的初态，默认使用固定种子控制的位置与朝向随机初始化。

## 真机单位接口

仿真内部始终使用弧度。正向增大夹爪角度表示张开；实际使用的开闭命令与释放阈值见配置和 `P1_REPORT.md`。

`LeRobotCalibration` 提供 `sim_radians = real_position * scale + offset` 及反向转换。六项比例、偏置和真机单位必须来自实际机器人标定；`configs/real_calibration.example.yaml` 有意保留空值。P1 不连接真机。

## 开发与阶段状态

计划、技术发现和进度分别记录在 `task_plan.md`、`findings.md`、`progress.md`。实际参数、运行命令和验收结论统一见 `P1_REPORT.md`。

## P2 专家控制器

`ScriptedExpert`（脚本专家）以方块真值驱动有限状态机和朝向感知逆运动学，全部实际动作使用 `env.step`。最终独立种子 31000～31099 取得 100/100 真实抓取放置成功，平均 6.941 秒；详细标准和结果见 [P2_REPORT.md](P2_REPORT.md)。

```bash
.venv/bin/python scripts/evaluate_expert.py --seed-start 31000 --count 100 --output artifacts/p2/review_acceptance
.venv/bin/python scripts/record_expert.py --output artifacts/p2/review_videos
.venv/bin/python scripts/verify_top_rotation.py
```

逐回合数值记录位于 `results/p2/acceptance_top_cw90_31000_31099/`；完整三视角成功视频与单独标注的受控空抓诊断视频保留服务器 `artifacts/p2/videos_top_cw90/`。P2 已通过负责人验收；P3 数据采集结果见下文。

## P3 示教数据

已按用户确认的右侧视觉版本，采用保留适度反光的柔和光照，重新采集 **200 条严格成功示教**：180 条训练、20 条验证，共 27,763 个动作、27,963 个观测。200 次正式尝试全部成功，完整性检查通过，随机 10 条保存动作回放全部成功且状态、时间戳与图像一致。详情见 [P3_REPORT.md](P3_REPORT.md)。

当前正式 HDF5（分层数据文件）保留服务器：

`/home/hanjinwei/p1/so101_sim2real/datasets/p3/formal_soft_gloss_v1/demonstrations.hdf5`

文件约 454 MB。本轮清单、逐回合记录、分布统计、样本截图和验收记录位于 [results/p3_soft_gloss/](results/p3_soft_gloss/)。每条轨迹含 T+1 个观测、T 个实际执行器动作；物体真值和专家阶段仅保存为诊断元数据。

正式视觉配置是 [configs/p3_soft_gloss.yaml](configs/p3_soft_gloss.yaml)，与已确认的右侧预览相同。后续使用本轮数据时，环境应加载该配置或数据清单中的完整配置。原始 `configs/p1.yaml` 和旧光照数据 `datasets/p3/formal_v2/` 保留；旧报告见 [results/p3/REPORT_original_lighting.md](results/p3/REPORT_original_lighting.md)。

```python
from so101_sim2real.dataset import HDF5Demonstrations

with HDF5Demonstrations("datasets/p3/formal_soft_gloss_v1/demonstrations.hdf5") as dataset:
    train_ids = dataset.episode_ids("train")
    episode = dataset.read_episode(train_ids[0])
    transition = dataset.transition(train_ids[0], 0)
```

```bash
.venv/bin/python scripts/check_demonstrations.py datasets/p3/formal_soft_gloss_v1/demonstrations.hdf5 --report artifacts/p3/review_integrity.json
.venv/bin/python scripts/replay_demonstrations.py datasets/p3/formal_soft_gloss_v1/demonstrations.hdf5 --report artifacts/p3/review_replay.json

# 后续重新采集时指定当前视觉配置，并使用新的输出目录
.venv/bin/python scripts/collect_demonstration_batches.py --config configs/p3_soft_gloss.yaml --output datasets/p3/new_soft_gloss_run --workers 2 --episodes-per-worker 20
```

短批次采集的两个进程共享一张空闲渲染卡。数据、外网依赖和 GitHub 推送均在服务器执行。P3 已验收，P4 正在使用新版数据训练，结果见下文。

## 扩展任务分布

新版 configs/task_wide_v2.yaml 将方块随机位置扩展到X17～27厘米、Y-12～6厘米，面积为原来的3.03倍。边界54/54和独立随机100/100完整专家抓放通过，全部初态至少一路相机可见。见 [任务分布扩展报告](TASK_DISTRIBUTION_V2_REPORT.md)。新版正式数据采集与策略训练尚未启动。

## 冻结策略泛化评测

直接使用P4第250轮模型，比较扩大任务范围及光照、物块质量、颜色变化，共9组各50回合。运行协议、最终表格和曲线见 [ROBUSTNESS_REPORT.md](ROBUSTNESS_REPORT.md)。

## P4 卷积扩散策略基线

已完成250轮训练及五个节点各50回合评测。最佳第250轮严格成功49/50（98%）。模型采用官方双路残差视觉编码器和条件一维去噪网络，完整权重与视频留在服务器。

详见 [P4_REPORT.md](P4_REPORT.md) 和 [results/p4/](results/p4/)。使用 configs/p4_cnn_dp.yaml 和 scripts/run_p4.py 可恢复原任务；已有分片不会重复评测。


## USB-A插入任务

新增SO101USBInsertion-v0：固定朝上的USB-A母口、真实摩擦夹持的自由插头，复用SO101、双相机和六维绝对关节动作。USB任务使用20赫兹控制与1毫秒物理步长，静态资产已包含，无需安装mjfit。

~~~bash
MUJOCO_GL=egl .venv/bin/python scripts/preview_usb_insertion.py
MUJOCO_GL=egl .venv/bin/python scripts/run_usb_insertion.py --fixed --video
MUJOCO_GL=egl .venv/bin/python scripts/run_usb_insertion.py --seed 91100 --episodes 20
MUJOCO_GL=egl .venv/bin/python scripts/check_usb_insertion.py
~~~

配置见[configs/usb_insertion.yaml](configs/usb_insertion.yaml)，实际记录与全部命令见[USB_INSERTION_REPORT.md](USB_INSERTION_REPORT.md)。固定演示1/1、随机专家20/20成功，三个物理反例均被拒绝，原任务回归21/21通过。视频与原始轨迹保存在服务器experiments/usb_insertion_v1。


## USB-P3示教数据

双相机256像素的USB示教200条，180训练/20验证，数据与PickPlace独立保存在服务器。相机配置见configs/usb_dataset_v1.yaml，实际采集与回放结果见[USB_DATASET_REPORT.md](USB_DATASET_REPORT.md)。可用check_demonstrations.py --task usb检查，replay_usb_demonstrations.py回放，HDF5Demonstrations读取策略观测。
