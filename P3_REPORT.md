# P3 自动化示教数据采集报告

日期：2026-12-04（北京时间）

## 当前结论

已按用户选定的右侧版本，使用 **适度反光的柔和光照**，重新执行并采集 **200 条严格成功示教轨迹**：180 条训练、20 条验证。新数据作为后续训练的当前版本，原始光照数据独立保留。

本轮全部 200 次正式采集成功，无失败或进程中断。全量检查通过；按预先固定规则随机抽取的 10 条正式轨迹，执行保存动作后全部真实成功，机器人状态、方块位姿、时间戳、奖励、终止信号与图像均一致。

| 项目 | 本轮实际结果 |
|---|---:|
| 训练 / 验证轨迹 | 180 / 20 |
| 正式采集尝试 / 严格成功 | 200 / 200 |
| 专家判据失败 / 技术中断 | 0 / 0 |
| 动作 / 观测 | 27,763 / 27,963 |
| 双相机 RGB（红绿蓝）图像 | 55,926 张 |
| 动作前对齐 / 实际指令检查 | 各 27,763 次，通过 |
| 平均轨迹长度 / 时长 | 138.815 步 / 6.94075 秒 |
| 最短 / 最长时长 | 6.8 / 7.0 秒 |
| 完整性检查 | 200 条全部通过，无缺帧或恒定空白帧 |
| 正式保存动作回放 | 10/10 成功且一致 |
| 正式文件大小 | 454,021,748 字节，约 454.0 MB |

当前 HDF5（分层数据文件）仅保存在服务器：

`/home/hanjinwei/p1/so101_sim2real/datasets/p3/formal_soft_gloss_v1/demonstrations.hdf5`

## 采用的视觉配置

正式配置为 [configs/p3_soft_gloss.yaml](configs/p3_soft_gloss.yaml)，与用户确认的右侧 `p1_soft_gloss_preview.yaml` 参数相同。桌面、塑料外壳和黑色电机保留适度高光，降低整体过曝。

| 光照项 | 数值 |
|---|---|
| 相机补光：环境 / 漫反射 / 镜面反射 | 0.28 / 0.10 / 0.12，各 RGB 通道相同 |
| 主光：漫反射 / 镜面反射 | 0.55 / 0.35，各 RGB 通道相同 |
| 主光方向 | (-0.35, 0.15, -1.0)，定向光 |
| 外壳镜面系数 / 光泽度 | 0.25 / 0.25 |
| 电机镜面系数 / 光泽度 | 0.35 / 0.40 |
| 桌面镜面系数 / 光泽度 | 0.30 / 0.25 |

保持白色机械臂外壳、黑色电机和黑色方块，顶视画面顺时针 90°，两路相机均为 128×128。机械臂控制器、碰撞几何、质量、摩擦、随机范围、相机位姿、20 Hz 控制、0.005 秒物理步长、六维绝对关节动作及严格成功判据均沿用 P2。

本轮是重新执行专家并观察得到的数据，未复制旧版图像或混入旧版轨迹。光照固定，无域随机化。

旧 `configs/p1.yaml` 保留原始外观以兼容历史记录。采集新版时必须显式指定新版配置；回放脚本自动从数据清单恢复完整配置。配置加载支持清单中的可选光照字段。

## 固定种子与初态覆盖

| 集合 | 实际使用种子 | 轨迹数 |
|---|---|---:|
| 独立试采 | 50000～50009 | 10 |
| 正式训练集 | 51000～51179 | 180 |
| 正式验证集 | 52000～52019 | 20 |
| 未来闭环测试 | 53000～53099 | 保留，本阶段未执行 |

沿用原先冻结的种子集合，便于比较光照版本；所有集合与 P2 验收种子 31000～31099 分离。备用种子未使用。训练和验证按完整回合划分。

初始位置与朝向仍均匀采样：X 范围 18～25 cm，Y 范围 -7～1.5 cm，旋转角范围 -180°～180°。实际样本覆盖 X=18.007～24.999 cm，Y=-6.986～1.500 cm，旋转角=-179.680°～178.590°；工作区 4×4 网格的 16 格均有样本。

## 数据接口与时间对齐

`expert.py` 未修改。所有实际动作经 `env.step(action)`（环境单步控制接口）执行，物体运动由物理接触产生。

`RecordingSO101Env`（采集环境封装）在动作前保存并核对 `o_t`（当前观测），再执行动作，读取按名称取得的实际执行器 `data.ctrl`（限幅后控制指令），然后追加 `o_(t+1)`（下一观测）。不使用执行后的视频回调采集动作标签。

每条轨迹保存 T 个动作和 T+1 个观测，包含最终观测。动作以 float64（64 位浮点数）保存，六个关节均以弧度表示；机器人观测为 float32（32 位浮点数）。

例如，训练回合 0 第 50 步实际夹爪指令为 -0.174529999 rad，下一时刻实测开度为 0.090498745 rad。动作标签保存实际指令。

```text
/episodes/episode_000000/
  observations/top_rgb       (T+1,128,128,3), uint8（8位无符号整数）
  observations/wrist_rgb     (T+1,128,128,3), uint8
  observations/robot_state   (T+1,6), float32，弧度
  observations/timestamp     (T+1,), float64，秒
  actions                    (T,6), float64，绝对关节位置指令
  rewards                    (T,), float32
  terminated                 (T,), bool（布尔值）
  truncated                  (T,), bool
  diagnostics/               方块真值、专家阶段和接触/物理监测数据
/splits/train                180 个回合编号
/splits/validation           20 个回合编号
```

图像采用 gzip（无损压缩）一级压缩。策略读取器 `HDF5Demonstrations`（示教数据读取器）仅返回两路图像和六维机器人状态作为策略观测，时间戳单独返回；物体真值和专家阶段保存在诊断元数据中。

## 实际验收

先独立采集并检查 10 条试验轨迹：10/10 严格成功，1,381 个动作、1,391 个观测、2,782 张图像全部通过检查，10 条保存动作回放全部成功。机器人状态、方块位姿和时间戳误差均为零。试采有极少像素出现 1/255 差异，最大逐回合平均差异为 7.2661×10^-8 个色阶，符合原先固定的图像容差。

正式采集采用 10 个不超过 20 回合的独立进程，最多两个进程共用 GPU（图形处理器）1，仅占用一张卡。采集与合并耗时约 48.68 秒，无中断。

完整性脚本读取所有 200 条轨迹和全部图像，检查尺寸、类型、有限数值、0.05 秒时间间隔、动作范围、传感器时间对齐、终止信号及严格成功属性，结果全部通过。

正式回放使用原先固定的随机数种子 54000，抽取 9 条训练轨迹和 1 条验证轨迹：

`51143, 51071, 51160, 51178, 51086, 51153, 51057, 51148, 51130, 52003`

10/10 真实成功且一致；机器人状态、方块位姿、时间戳及全部回放图像的最大绝对差异均为零，奖励与终止信号全部匹配。严格成功要求真实双侧夹持并抬升至少 20 mm 持续至少 0.20 秒，搬运不脱落，放置释放后完成撤离且环境成功。

逐回合结果、全部尝试、完整性与回放记录见 [results/p3_soft_gloss/](results/p3_soft_gloss/)。

## 分布图与样本

已重新生成动作、机器人状态、长度、初始位置和朝向统计。归一化统计仅使用训练集动作时刻的状态和动作，验证集不参与拟合。

![动作分布](results/p3_soft_gloss/figures/action_distributions.png)

![机器人状态分布](results/p3_soft_gloss/figures/state_distributions.png)

![轨迹与初态覆盖](results/p3_soft_gloss/figures/trajectory_and_coverage.png)

样本图每行左侧为顶视、右侧为腕部，依次为初始、真实抬升、最终观测：

![当前光照训练样本](results/p3_soft_gloss/samples/sample_episode_000000.png)

另提供第二个训练样本和验证样本，见同目录。

## 版本、存放位置与运行命令

本轮全部采集与合并代码提交：`e6b7c7e274fe65a139ec8fc6e0ad6f92d502f854`。清单包含完整环境配置、专家配置、种子、划分、运行设备、每条轨迹来源及代码版本。

| 内容 | 路径 |
|---|---|
| 当前正式数据 | `datasets/p3/formal_soft_gloss_v1/demonstrations.hdf5` |
| 本轮独立试采 | `datasets/p3/pilot_soft_gloss_v1/` |
| 原始光照数据，独立保留 | `datasets/p3/formal_v2/demonstrations.hdf5` |
| 原始光照轻量记录与历史报告 | `results/p3/` |
| 本轮清单、尝试、逐回合表、统计与检查结果 | `results/p3_soft_gloss/` |
| 本轮服务器原始日志和检查输出 | `artifacts/p3/soft_gloss_recollection/` |
| 正式配置 / 冻结种子协议 | `configs/p3_soft_gloss.yaml` / `configs/p3_collection.json` |

大型数据和原始日志保存在服务器；GitHub 同步源码、配置、报告、数值记录、统计图与样本截图。外网操作由服务器直接完成。

```bash
cd /home/hanjinwei/p1/so101_sim2real

# 再次采集需使用新的输出目录
.venv/bin/python scripts/collect_demonstration_batches.py --config configs/p3_soft_gloss.yaml --output datasets/p3/new_soft_gloss_run --workers 2 --episodes-per-worker 20

.venv/bin/python scripts/check_demonstrations.py datasets/p3/formal_soft_gloss_v1/demonstrations.hdf5 --report artifacts/p3/review_soft_gloss_integrity.json
.venv/bin/python scripts/replay_demonstrations.py datasets/p3/formal_soft_gloss_v1/demonstrations.hdf5 --report artifacts/p3/review_soft_gloss_replay.json
.venv/bin/python scripts/analyze_demonstrations.py datasets/p3/formal_soft_gloss_v1/demonstrations.hdf5 --output artifacts/p3/review_soft_gloss_statistics
```

P3 本轮重采和检查已完成，等待负责人审查。未开始 P4 策略训练或 DSRL。
