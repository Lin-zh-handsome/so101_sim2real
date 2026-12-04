# P3 自动化示教数据采集报告

日期：2026-12-04（北京时间）

## 结论

P3 已完成 **200 条严格成功示教轨迹**，按完整回合划分为 **180 条训练、20 条验证**。正式数据共 **27,763 个动作、27,963 个观测**，每条均保存 T 个动作和 T+1 个观测，包括最终观测。

全量结构、时间、动作与图像检查通过。预先固定规则随机抽取的 10 条正式轨迹，使用保存的实际动作回放，**10/10 真实成功，状态、物体位姿、时间戳与奖励/终止信号完全一致**。

| 项目 | 实际结果 |
|---|---:|
| 训练/验证回合 | 180 / 20 |
| 成功完成并纳入的数据回合 | 200 |
| 已完成回合中的专家判据失败 | 0 |
| 原生进程技术中断 | 1，已恢复 |
| 动作 / 观测 | 27,763 / 27,963 |
| 两路 RGB（红绿蓝）图像总数 | 55,926 |
| 平均轨迹长度 | 138.815 控制步 |
| 最短 / 最长轨迹 | 136 / 140 控制步，即 6.8 / 7.0 秒 |
| 每步前置对齐检查 / 实际下发指令检查 | 各 27,763 次 |
| 正式 HDF5（分层数据文件）大小 | 515,263,636 字节，约 515.3 MB |

正式文件仅保存在服务器：

`/home/hanjinwei/p1/so101_sim2real/datasets/p3/formal_v2/demonstrations.hdf5`

## 固定条件与独立种子

继续使用 P2 最终环境：白色机械臂外壳、黑色电机与方块、顶视画面顺时针 90°、双相机 128×128、20 Hz 控制、0.005 s 物理步长、六维绝对关节位置动作及原有严格成功判据。专家控制策略、物理参数与奖励未修改。

| 集合 | 实际使用的种子 | 回合数 |
|---|---|---:|
| 试验轨迹 | 50000～50009 | 10，独立保存 |
| 正式训练集 | 51000～51179 | 180 |
| 正式验证集 | 52000～52019 | 20 |
| 未来闭环测试 | 53000～53099 | 100 个保留种子，本阶段未执行 |

备用种子在采集前固定，本次未使用；所有集合与 P2 验收种子 31000～31099 分离。完整主种子、备用种子、配置与实际回合索引保存在 `manifest.json`（数据清单）中。训练与验证以完整回合分组。

初始位置与朝向仍按原环境均匀采样。实测初态范围：X=18.007～24.999 cm，Y=-6.986～1.500 cm，旋转角=-179.680°～178.590°。预设工作区的 4×4 网格中，16 格均有样本。光照、相机位姿、质量与摩擦参数保持固定。

## 观测与动作时间对齐

`expert.py` 保持 P2 版本。新增 `RecordingSO101Env`（采集环境封装）在环境接口处记录：

1. 执行动作前，保存并核对当前 `o_t`（观测）、仿真时间和关节状态。
2. 调用原有 `env.step(a_t)`（单步控制接口）。
3. 从按名称取得的执行器 `data.ctrl`（实际控制指令）读取限幅后动作，记录奖励及终止信号。
4. 追加 `o_(t+1)`（下一时刻观测），保留最后的 `o_T`（最终观测）。

采集不使用原有执行后的视频回调。动作以 float64（64 位浮点数）保存，保留实际执行器指令精度；机器人观测保持 float32（32 位浮点数）。

例：回合 `episode_000000` 的夹紧阶段，第 50 步实际夹爪动作是 **-0.174529999 rad**，下一时刻实测夹爪位置是 **0.090498745 rad**。方块阻挡使实测开度与闭合指令不同，动作标签保留的是实际下发指令。

## HDF5 结构与读取

```text
/episodes/episode_000000/
  observations/top_rgb       (T+1,128,128,3), uint8（8位无符号整数）
  observations/wrist_rgb     (T+1,128,128,3), uint8
  observations/robot_state   (T+1,6), float32，弧度
  observations/timestamp     (T+1,), float64，秒
  actions                    (T,6), float64，限幅后绝对关节目标，弧度
  rewards                    (T,), float32
  terminated                 (T,), bool（布尔值）
  truncated                  (T,), bool
  diagnostics/               物体位姿、阶段、接触力及物理监测数据
/splits/train                180个回合编号
/splits/validation           20个回合编号
```

图像采用 gzip（无损压缩）一级压缩。单个正式文件独立包含全部 200 条轨迹及划分索引；源分片路径仅用于溯源。

`HDF5Demonstrations`（回合读取器）的策略观测键固定为 `top_rgb`、`wrist_rgb`、`robot_state`；时间戳单独返回，诊断真值不进入策略输入。`transition()`（转移读取接口）按同一回合返回当前观测、动作、奖励、下一观测及终止信号。

## 全量完整性与回放验收

完整性脚本读取了全部 55,926 幅 RGB 图像，检查全部轨迹尺寸、类型、有限数值、20 Hz 时间间隔、动作范围、传感器时间戳、终止信号及 P2 严格成功状态。没有结构错误、缺帧或恒定空白帧。

正式回放采用采集前固定的选择规则：随机数种子 54000，分层随机抽取 9 条训练轨迹、1 条验证轨迹。回放直接执行 HDF5 中的保存动作。

| 回合编号 | 初态种子 | 划分 | 任务回放 | 最大状态误差 / rad |
|---|---:|---|---|---:|
| episode_000143 | 51143 | 训练 | 通过 | 0 |
| episode_000071 | 51071 | 训练 | 通过 | 0 |
| episode_000160 | 51160 | 训练 | 通过 | 0 |
| episode_000178 | 51178 | 训练 | 通过 | 0 |
| episode_000086 | 51086 | 训练 | 通过 | 0 |
| episode_000153 | 51153 | 训练 | 通过 | 0 |
| episode_000057 | 51057 | 训练 | 通过 | 0 |
| episode_000148 | 51148 | 训练 | 通过 | 0 |
| episode_000130 | 51130 | 训练 | 通过 | 0 |
| episode_000183 | 52003 | 验证 | 通过 | 0 |

实测最大机器人状态误差 **0 rad**、物体位姿误差 **0**、时间戳误差 **0 s**；所有奖励及终止信号一致。回放图像最大差异 **1/255**，最大回合平均差异 **3.63e-07/255**。采集前已固定图像检查容差为单通道最多 1/255、回合平均不超过 1e−5/255；状态、位姿、时间与信号独立严格检查。

试验阶段 10 条轨迹先完成全量检查与全部动作回放，物理状态误差为 0。试验中的像素末位差异与判据调整记录保留在试验报告中。

## 中断恢复与代码版本

首版长进程在完成 112 条成功轨迹后发生原生段错误，库内原因未确认。已保留该运行的部分文件和尝试记录；112 个完整、已刷写回合可读。后续使用每进程最多 20 回合的独立进程，两进程共享本次选定的单张渲染卡，补采剩余 68 条训练和 20 条验证轨迹，再合并为正式文件。

恢复后的全部 200 条轨迹重新通过完整性检查，随机回放同时覆盖了恢复回合和补采回合。原生中断与已完成回合的专家成功/失败分别记录，中断时尚未完成的专家结果不作推定。

原始记录回合保留采集代码版本 `c7853ea`，补采回合保留 `6a01643`；各回合属性和清单均记录完整代码提交号、来源文件与来源回合。专家基线为已验收提交 `244cbf2`，控制策略未调整。全部已完成采集尝试及技术事件见 `attempts.csv`（尝试表）与 `collection_events.json`（运行事件）。

## 分布统计与样本截图

已输出六个关节的动作分布、机器人状态分布、轨迹长度、初始位置及朝向覆盖图。训练集和验证集分别统计。`normalization_train_only.json`（仅训练集归一化统计）使用训练回合在动作时刻的观测与动作计算，验证集不参与拟合。

![动作分布](results/p3/figures/action_distributions.png)

![机器人状态分布](results/p3/figures/state_distributions.png)

![轨迹与初态覆盖](results/p3/figures/trajectory_and_coverage.png)

样本图每行左侧为顶视、右侧为腕部，依次展示初始观测、真实抬升和最终观测：

![训练样本](results/p3/samples/sample_episode_000000.png)

另提供第二个训练样本和一个验证样本，详见 `results/p3/samples/`。

## 交付与运行命令

源码与轻量级验收资料已准备上传 GitHub；大型 HDF5 与原始运行文件保留服务器。

| 内容 | 路径 |
|---|---|
| 采集封装、HDF5 写入与读取 | `so101_sim2real/dataset.py` |
| 短批次采集与合并 | `scripts/collect_demonstration_batches.py` |
| 单工作进程采集 | `scripts/collect_demonstrations.py` |
| 全量检查 / 保存动作回放 | `scripts/check_demonstrations.py`、`replay_demonstrations.py` |
| 统计与样本截图 | `scripts/analyze_demonstrations.py` |
| 冻结种子及数据协议 | `configs/p3_collection.json` |
| 清单、逐回合表、统计与验收结果 | `results/p3/` |
| 正式 HDF5 | `datasets/p3/formal_v2/demonstrations.hdf5` |
| 独立试验数据 | `datasets/p3/pilot_v1/` |

```bash
cd /home/hanjinwei/p1/so101_sim2real
.venv/bin/python scripts/check_demonstrations.py datasets/p3/formal_v2/demonstrations.hdf5 --report artifacts/p3/review_integrity.json
.venv/bin/python scripts/replay_demonstrations.py datasets/p3/formal_v2/demonstrations.hdf5 --report artifacts/p3/review_replay.json
.venv/bin/python scripts/analyze_demonstrations.py datasets/p3/formal_v2/demonstrations.hdf5 --output artifacts/p3/review_statistics
```

重新采集时使用新的输出目录：

```bash
.venv/bin/python scripts/collect_demonstration_batches.py --output datasets/p3/new_run --workers 2 --episodes-per-worker 20
```

本阶段未训练策略网络或接入 DSRL。P3 数据与验收材料交付后，等待负责人审查并下达 P4。
