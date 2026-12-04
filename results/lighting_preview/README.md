# 顶视过曝调整预览

使用正式示教种子 51003 的同一动作序列与相同时刻进行实际渲染。对照图左侧为当前 P3 光照，右侧为柔和哑光预览；依次为顶视初态、顶视抬升、腕部抬升。

![前后对照](comparison.png)

当前配置叠加了相机灯环境光 0.45、漫反射 0.6 和主灯漫反射 0.8。预览将相机灯环境光设为 0.28、漫反射设为 0.1，主灯漫反射设为 0.55，并关闭镜面高光、使用哑光材质。机械臂外壳仍为白色，电机与方块仍为黑色。

同一初始顶视帧中，近纯白像素（RGB 三通道均 ≥250）占比由 51.2953% 降为 0%。两版保存动作回放均满足严格成功条件，机器人状态、方块位姿、时间及奖励/终止信号与正式轨迹一致。

- 配置：`configs/p1_matte_preview.yaml`
- 渲染脚本：`scripts/preview_lighting.py`
- 数值记录：`comparison_metrics.json`

这是独立预览配置。默认 `configs/p1.yaml` 和已采集的 200 条 P3 示教数据保持原版光照。采用新光照时，应在训练前同步更新两路示教图像。

```python
from so101_sim2real import SO101PickPlaceEnv
env = SO101PickPlaceEnv(config_path="configs/p1_matte_preview.yaml")
```
