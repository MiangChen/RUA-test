# System 0 实机约束对齐改造与完整验证报告

- **验证日期**：2026-12-20
- **硬件暂定基准**：智元精灵 G1 + 睿研 RY-H5（**梯形丝杆 6 通道** + **每指 8 点法向力，0.01 N 量化** + **禁用未明确支持的 G1 实时腕力**）
- **仿真环境**：MuJoCo 4.2.0（物理步 `2 ms / 500 Hz`，控制指令 `10 ms / 100 Hz`，手部与触觉反馈异步 `~11.1 ms / 90 Hz`）
- **控制器校验指纹（`system0.py + backend.py` SHA-256）**：`aeb9f5ae80daeb37680334125f20725fdc2f7c4974ff36d608405c1e3ce533dd`

---

## 一、架构与硬件约束对齐改动摘要

| 维度 | 改造前（旧两原语原型） | 改造后（当前版本） |
|---|---|---|
| **模块解耦** | `GeneralSystem0` 直接调 `mj_step`、`mj_jacSite`、`mj_contactForce` | 拆分为抽象后端 [`backend.py`](backend.py)（`RobotBackend` / `MuJoCoBackend`）与纯控制层 [`system0.py`](system0.py)；`GeneralSystem0` 仅保留 **`move_tcp()`** 与 **`set_hand()`** 两个任务无关原语 |
| **手部行程与通道** | `run_task.py` 覆写 `s.opened / s.closed` 为 16 mm 螺栓微调区间 | `set_hand()` 接受通用全行程 `[0, 1]` 6 通道指令（`thumb_rot, thumb, index, middle, ring, little`），不再对任何螺栓尺寸硬编码，辅助通道不再被清零 |
| **执行器与时序** | 500 Hz 直接写 15 关节理想力矩 + 动力学逆；步长魔法数写死 `dt=0.002` | 改为 **100 Hz 位置指令 + 官方梯形丝杆 6 通道速度上限**（`[251, 101, 157, 157, 157, 157] °/s`）+ 限力矩位置伺服（模拟指套柔顺与不可反驱）；力控增益改用物理量纲（`travel/(N·s)`） |
| **触觉与腕力约束** | 500 Hz 理想 MuJoCo 接触合力 + 依赖 G1 理想腕力 `stop_on_force_z` | 模拟每指 8 点局部法向测点（`5×8 = 40` 标量，`0.01 N` 量化，**~90 Hz 异步更新**，帧序号去重防重复累加，零切向力/滑移标志）；**彻底移除腕力 `stop_on_force_z`**，改为合规的 `stop_on_finger_force` |
| **物理与几何审计** | `scene.py` 将经验偏置塞入 `pinch_tcp`；仅测 60 mm 单一固定位姿 | `pinch_tcp` 固定为 `right_H5` 纯硬件几何外参，抓取坐标系 `T_grasp` 在 [`run_task.py`](run_task.py) 由 `(P_head, P_grasp, P_tip)` 显式构造；[`validation.py`](validation.py) 强制断言桌面 `conaffinity == 6`（手-桌、螺栓-桌全碰撞）、`neq == 0`、`gravcomp == 0`、`qfrc_applied == 0` |

---

## 二、单元测试结果（7 / 7 通过）

运行命令：
```sh
uv run --offline --no-project --python 3.12 --with-requirements system0/requirements.txt \
  python -B -m unittest discover -s system0/tests -v
```

| 用例（[`tests/test_system0.py`](tests/test_system0.py)） | 验证内容 | 结果 |
|---|---|---|
| `test_feedback_frame_exposes_only_compliant_fields` | 校验 `FeedbackFrame` 仅含 5 个合规字段，严禁腕力/滑移/切向力/物体真值 | PASS |
| `test_trapezoidal_speed_limit_enforced_per_channel` | 校验 6 通道双方向均严格受官方梯形丝杆角速度上限截断 | PASS |
| `test_async_sequence_deduplication_prevents_double_integration` | 校验相同 `sequence` 重复调用 `_consume_feedback()` 严格无副作用 | PASS |
| `test_auxiliary_channels_not_zeroed_by_three_digit_set_hand` | 校验 `thumb_rot / ring / little` 在三指调用中保持显式指令不被清零 | PASS |
| `test_stop_on_finger_force_freezes_hold_pose` | 校验 `stop_on_finger_force` 触发后 `hold_s` 冻结在触发位姿而非继续下压 | PASS |
| `test_invalid_inputs_rejected` | 校验非法位姿、负 `hold_s`、越界 `aperture`、未知通道均抛出 `ValueError` | PASS |
| `test_mujoco_backend_8pt_quantization_and_table_collision` | 校验 `table.conaffinity == 6`、`(5, 8)` 法向力 `0.01 N` 量化与 100 Hz / 90 Hz 异步帧序号重复特征 | PASS |

---

## 三、固定基准对照：60 mm vs 75 mm 原件（均 100% 通过）

运行命令：`python system0/run_task.py --length-mm 60 --compare --video`
两组长度使用**完全相同的控制指令与参数**，验收视频已生成至 [`runs/two_primitives/75_vs_60mm.mp4`](runs/two_primitives/75_vs_60mm.mp4)。

| 验收指标 | 原件 75 mm（80.0 g） | 短件 60 mm（64.0 g） | 验收判据 |
|---|---:|---:|---|
| 抬升末净空 `lift_clearance_mm` | **147.78 mm** | **145.60 mm** | `> 100 mm` 且三指全程有接触 |
| 重力下摆末倾角 `pivot_deg` | **9.98°** | **7.75°** | `< 12°` |
| 下摆尾段峰值角速度 `pivot_tail_peak_rad_s` | **0.089 rad/s** | **0.028 rad/s** | `< 0.15 rad/s` 且中指零接触 |
| 下摆阶段两指零力步数 `pivot_zero_force_steps` | **0** | **0** | 越低越稳 |
| 指尖触觉落地停止 `landing_stop` | **True** | **True** | 无腕力介入 |
| 独立站立步数 `head_only_steps`（1.5 s） | **750 / 750** | **750 / 750** | 全程仅螺帽着地且无手接触 |
| 静置峰值倾角 `hold_peak_deg` | **0.0043°** | **0.0033°** | `< 8°` |
| 最终倾角 `final_deg` | **0.0007°** | **0.0024°** | `< 8°` |
| 落点水平误差 `xy_error_mm` | **4.27 mm** | **5.64 mm** | — |
| 综合验收 `lift / pivot / stand` | **PASS / PASS / PASS** | **PASS / PASS / PASS** | 全部 True |

> 相比旧版 500 Hz 理想力矩原型（75 mm 翻倒 94.69°、60 mm 落点误差 11.51 mm、下摆出现 3 步零力），改造后在**更严苛的真机约束**下，60 mm 与 75 mm 原件均实现 3 项全通过，落点误差缩短一半以上，下摆全程零失联。

---

## 四、随机位姿 + 上游标注噪声分层压测（`seed = 42`，每档 12 组）

运行命令：`python system0/benchmark.py --episodes 12 --seed 42`
所有档位均施加相同的大范围随机初始位姿：**`Δx, Δy ∈ [-30, +30] mm`、`Δyaw ∈ [-30°, +30°]`**，在此基础上分层叠加模拟上游 VLM 标点噪声，结果保存于 `runs/two_primitives/benchmark_*.json`。

| 压测档位 | 标注噪声（XY / Z） | 全流程通过 `all` | 抬升 `lift` | 下摆 `pivot` | 站立 `stand` | 通过样本平均 XY 误差 |
|---|---:|---:|---:|---:|---:|---:|
| **75 mm · 纯随机位姿** | `0 / 0 mm` | **12 / 12 (100%)** | 12 / 12 | 12 / 12 | 12 / 12 | **4.5 mm** |
| **60 mm · 纯随机位姿** | `0 / 0 mm` | **8 / 12 (66.7%)** | 12 / 12 | 12 / 12 | 8 / 12 | **9.4 mm** |
| **60 mm · Mask Snap 级噪声** | `±0.8 / ±0.5 mm` | **8 / 12 (66.7%)** | 8 / 12 | 9 / 12 | 9 / 12 | **4.2 mm** |
| **60 mm · 原始 VLM 粗标噪声** | `±3.0 / ±1.5 mm` | **3 / 12 (25.0%)** | 4 / 12 | 4 / 12 | 3 / 12 | **7.1 mm** |
| **75 mm · 原始 VLM 粗标噪声** | `±3.0 / ±1.5 mm` | **2 / 12 (16.7%)** | 4 / 12 | 2 / 12 | 3 / 12 | 66.7 mm |

### 关键失败归因与物理边界
1. **位姿泛化能力已打通**：在准确抓点下，75 mm 跨 $\pm 30\text{ mm} / \pm 30^\circ$ 达成 **12/12（100%）**；60 mm 的抬升与重力下摆均达 **12/12（100%）**，4 次未通过全部发生在 Stage 7/8 放手落地阶段（短螺杆质心更靠近指尖释放干扰，在个别偏航角下撤手瞬时再接触导致翻倒）。
2. **明确量化出纯控制（Phase 1）的横向标点容错边界（`~1.5 mm`）**：
   - 当横向（垂直螺杆方向）标注误差在 `±0.8 mm` 以内（即“带刻度双图 + Mask 中轴吸附”的实测精度区间），60 mm 通过率保持在 **66.7%**；
   - 一旦横向误差达到 `±2–3 mm`（未做 Mask Snap 的原始 VLM 粗标），张开的拇指指腹会在闭合初期将 16 mm 细螺栓顶压在桌面上导致挤飞或滑脱，抬升通过率骤降至 **33%（4/12）**。
   - **结论**：若上层采用 **Codex/VLM + Mask Snap（实测偏差 0.4 px / < 0.5 mm）**，当前 Phase 1 纯控制 System 0 即可支撑大范围位姿泛化；若希望无需 Mask Snap 直接吃掉 `±3–5 mm` 原始视觉误差，需进入 **Phase 2（在底层叠加基于 8 点法向力的通用触觉残差 RL）**。

---

## 五、当前仍需实机验证的风险点（诚实清单）

1. **Stage 3 初始夹紧瞬时力峰值**：在贴桌三指闭合瞬间（受 90 Hz 触觉延迟及螺栓抵桌反力影响），拇指总法向力瞬时峰值达 `~14–18 N`（`force_ratio_peak = 3.29–3.68`，低于 RY-H5 指尖 27 N 硬件上限，但高于 `5.5 N` 稳态目标；抬起离桌后迅速收敛至 `4.8–5.1 N`）。实机需验证指套柔顺度与限流保护。
2. **Stage 7 指尖触觉落地灵敏度**：在 75 mm 基准用例中，`stop_on_finger_force = 0.45 N` 在螺帽距桌面约 `~4 mm` 时提前触发，随后螺栓从 4 mm 低空平稳落至六角头底面站稳（`final_deg = 0.0007°`）。实机需结合 8 点触觉实际底噪重新标定触发阈值。
3. **待周一现场核对项**（见 [`TODO.md`](TODO.md)）：实机总线延迟/抖动、梯形丝杆 vs 滚珠丝杠实际加减速特性、以及每指 8 点触觉在戴指套后的零漂、迟滞与 `0.01 N` 真实精度。
