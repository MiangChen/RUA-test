# 机器人拿螺丝仿真环境搭建

## 软件版本

| 项目 | 版本 |
| --- | --- |
| 操作系统 | Ubuntu 26.04 |
| 仿真平台 | Isaac Sim 5.1 |

## 机器人配置

| 模块 | 配置与说明 |
| --- | --- |
| 轮式双臂本体 | 智元 G1，和 rrd 中机器人的正向运动学几乎一致 |
| 灵巧手 | 睿研 RY-H5，和 rrd 中的手腕外观几乎一致 |
| 摄像头 | 3 个，仿真中的标定方法：<br>- 左右两个腕部相机：优化仿真中腕部相机看到的灵巧手掌根姿态和 rrd 中掌根的像素误差<br>- 头部相机：比较前臂、腕部支架螺丝等特征点 |

## 仿真视频

1. **无模型训练方案（只能仿真）**
   - **观测**：使用仿真真值读取螺栓的位置 + 尺寸
   - **控制方案**：逆向运动学求解拿取方式
   - **控制策略**：先用 3 个手指拿起螺丝，抬高后，松掉第三根手指，控制另外 2 个手指的力度，让螺丝能够在重力作用下自然下垂又不掉落，然后将螺丝放到桌面上。
   - **视频**：[demo_g1_ryh5_inhand_random_rule_method.mp4](results/demo_g1_ryh5_inhand_random_rule_method.mp4)

   [![demo_g1_ryh5_inhand_random_rule_method](results/keyframes_g1_ryh5_inhand/03_release_1finger_pivot.png)](results/demo_g1_ryh5_inhand_random_rule_method.mp4)

2. **模型训练方案（可以 sim2real）**
   - 待补充
