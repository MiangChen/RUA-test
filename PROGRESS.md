# G1 + RY-H5 力反馈重力枢转

默认运行：`scripts/run_standup.sh --num-episodes 1 --seed 7`。

- 三指抓稳后抬升，松开中指，拇指和食指按 120 Hz 接触力反馈调节夹持。螺栓依靠重力枢转，再落桌、松手并保持直立。
- 固定种子 7 和随机种子 200 的仿真各通过 5/5。固定首轮离桌 142.09 mm，最大腕转 0.217°，空中转角 88.39°，终倾 0.028°，保持 0.60 s。
- `--open-loop` 仅用于消融。固定首轮关闭反馈后空中转角为 63.42°，虽落桌站稳，但未通过枢转判据。
- [运行与审计](README.md) · [控制、整机建模与三相机对齐](docs/g1_ryh5_gravity_pivot_report.md) · [RRD 辨识](docs/rrd_arm_identification.md)
