# RUABench 复现记录

记录日期：2026-12-21（Europe/London）

## 结论

- RUABench 仓库代码位于 `/home/ubuntu/Documents/RUABench`，当前工作树为 `main`，未修改源代码。
- 已下载官方 Hugging Face 数据集 `RLinf/RUABench` 的完整 `asset/**` 到 `/home/ubuntu/Documents/RUABench/assets`：9342 个文件、10,918,973,823 bytes（约 10.17 GiB）。
- 已复用 `/home/ubuntu/Documents/sharpa/.venv_isaacsim` 中已存在的兼容运行时；该目录只读参考，整个过程未向 `/home/ubuntu/Documents/sharpa` 写入任何文件。
- 已在本仓库创建轻量 RUABench 环境 `/home/ubuntu/Documents/RUABench/.venv-ruabench`，仅安装 RUABench editable package，不复制 Isaac Sim 大型依赖。
- `C-TR-01` 基础 headless 5 步仿真和 `CUP-SEARCH-01-DEX`（FR3 + Sharpa Wave01）headless 5 步仿真均实际启动 Isaac Sim、加载 USD、运行 PhysX 并生成结果文件。
- 额外尝试 Sharpa 20 步相机观测运行时，Isaac Sim 独立 renderer 进程在 `librtx.scenedb.plugin.so` 中以 `SIGSEGV`（exit `-11`）退出，RUABench 报告 `RuntimeError: renderer disconnected`。无相机 headless 路径不受影响；该问题保留为已定位但未强行修改二进制/驱动的兼容性阻塞项。

## 文档与依赖梳理

已阅读：

- `README.md`
- `README.zh-CN.md`
- `pyproject.toml`
- `scripts/install.sh`
- `scripts/download_assets.sh`
- `ruabench/runner/`、`ruabench/env/`、Sharpa 任务/机器人配置

官方仿真安装脚本 `scripts/install.sh isaac` 的目标版本为：

- Python 3.11
- PyTorch `2.7.0+cu128`
- Isaac Sim `5.1.0`
- Isaac Lab `v2.3.2`
- RUABench editable install

完整资产下载脚本为 `scripts/download_assets.sh --dir ./assets`，资产目录必须包含 `ASSET_VERSION.json`，运行时通过 `RUABENCH_USD_ASSETS` 指向该目录。

## 本机环境检查

硬件/系统：

- GPU：NVIDIA GeForce RTX 5090，显存 32607 MiB
- NVIDIA Driver：595.112.07
- `nvidia-smi` 报告 CUDA 13.2
- PyTorch CUDA runtime：12.8（`torch==2.7.0+cu128`）
- CPU：AMD Ryzen 9 9950X 16-Core Processor
- 内存：约 60 GiB
- 可用磁盘：开始约 533 GiB；资产下载后仍有约 520 GiB
- 系统无可用 `conda`/系统 `python`，但 `uv 0.11.26` 可用

只读检查到的外部环境：

```text
/home/ubuntu/Documents/sharpa/.venv_isaacsim
  Python 3.11.15
  isaacsim 5.1.0.0
  isaaclab 2.3.2.post1
  torch 2.7.0+cu128
  torchvision 0.22.0+cu128
```

兼容性验证：

```text
torch.cuda.is_available() = True
torch.cuda.get_device_name(0) = NVIDIA GeForce RTX 5090
ruabench.__version__ = 0.2.0
```

## 环境激活与运行

推荐使用本仓库的轻量环境，并通过 `PYTHONPATH` 只读复用外部 Isaac Sim site-packages：

```bash
cd /home/ubuntu/Documents/RUABench
source .venv-ruabench/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export RUABENCH_USD_ASSETS="$PWD/assets"
export PYTHONPATH="/home/ubuntu/Documents/sharpa/.venv_isaacsim/lib/python3.11/site-packages:${PYTHONPATH:-}"
```

若直接使用已经匹配好的外部解释器，可运行：

```bash
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
export RUABENCH_USD_ASSETS=/home/ubuntu/Documents/RUABench/assets
/home/ubuntu/Documents/sharpa/.venv_isaacsim/bin/python -m ruabench list
```

本地环境的 RUABench 安装确认：

```bash
uv pip install --python .venv-ruabench/bin/python --no-deps -e .
PYTHONPATH=/home/ubuntu/Documents/sharpa/.venv_isaacsim/lib/python3.11/site-packages \
  .venv-ruabench/bin/python -m ruabench list
```

`list` 输出 73 行任务配置。

## Sharpa 入口与配置

单臂 FR3 + Sharpa Wave01：

- 机器人配置：`ruabench/configs/robots/fr3_sharpa.yaml`
- 机器人模型：`ruabench/configs/robots/models/fr3_sharpa.yaml`
- USD：`assets/robots/fr3_sharpa/FR3_Sharpa_right.usd`
- cuRobo 模型：`assets/robots/fr3_sharpa/curobo.yaml`
- 任务示例：`ruabench/task/config/target_selection/find_ball_single_dex/task.yaml`
- 任务 ID：`CUP-SEARCH-01-DEX`
- 观测中启用 tactile feedback；FR3 7 DoF + Sharpa 22 DoF = 29 DoF

双臂 ARX5 + 双 Sharpa Wave01：

- 机器人配置：`ruabench/configs/robots/arx5_sharpa_dual.yaml`
- 单臂变体：`ruabench/configs/robots/arx5_sharpa_single.yaml`
- 左右模型：`ruabench/configs/robots/models/arx5_sharpa_left.yaml`、`arx5_sharpa_right.yaml`
- USD：`assets/robots/arx5_sharpa/arx5_sharpa_left_compliant.usda`、`arx5_sharpa_right_compliant.usda`
- 相关任务：`ruabench/task/config/reactive_control/pour_tea_dual_dex/task.yaml`、`motion_prediction/load_eggs_dual_dex/task.yaml`
- 策略/Agent 适配器：`policy/agent/rpent/robots/ruabench_dual_arx5_sharpa/`

FR3 Sharpa 的 Agent 适配器：`policy/agent/rpent/robots/ruabench_fr3_sharpa/`。

## 资产获取

已执行：

```bash
cd /home/ubuntu/Documents/RUABench
bash scripts/download_assets.sh --dir ./assets
```

资产版本清单：`assets/ASSET_VERSION.json`。

若只需最小 Sharpa 集合，可从同一数据集下载以下目录并补齐其 USD 依赖：

```text
asset/robots/fr3_sharpa/**
asset/robots/arx5_sharpa/**
asset/scenes/**
asset/objects/**
asset/materials/**
```

官方脚本支持断点续传及 `--use-mirror`；全量方式最稳妥，且本机约 10.17 GiB 资产占用可接受。

## 配置检查与实际验证

配置合并检查均通过（exit code 0）：

```bash
/home/ubuntu/Documents/sharpa/.venv_isaacsim/bin/python -m ruabench run \
  --task C-TR-01 --check-config

/home/ubuntu/Documents/sharpa/.venv_isaacsim/bin/python -m ruabench run \
  --task CUP-SEARCH-01-DEX --check-config
```

官方基础 headless 烟测：

```bash
/home/ubuntu/Documents/sharpa/.venv_isaacsim/bin/python -m ruabench run \
  --task C-TR-01 --steps 5 --no-camera \
  --output outputs/ruabench_smoke \
  2>&1 | tee outputs/logs/c-tr-01-smoke.log
```

结果：Isaac Sim 5.1.0、PhysX、RTX 5090 均初始化成功；短预算自然以 `task_step_budget_exhausted` 结束，`infrastructure_error=null`。

Sharpa Wave01 headless 烟测：

```bash
/home/ubuntu/Documents/sharpa/.venv_isaacsim/bin/python -m ruabench run \
  --task CUP-SEARCH-01-DEX --steps 5 --no-camera \
  --output outputs/sharpa_smoke \
  2>&1 | tee outputs/logs/cup-search-01-dex-smoke.log
```

结果：FR3 + Sharpa USD、转盘/杯子/球资产、tactile/contact 配置和 PhysX 均成功建立；`infrastructure_error=null`，短预算以 `task_step_budget_exhausted` 结束。

产物：

- `outputs/ruabench_smoke/result.json`
- `outputs/sharpa_smoke/result.json`
- `outputs/ruabench_smoke/runtime/physics/logs/Kit/Isaac-Sim/5.1/kit_20261221_024927.log`
- `outputs/sharpa_smoke/runtime/physics/logs/Kit/Isaac-Sim/5.1/kit_20261221_024955.log`
- `outputs/logs/c-tr-01-smoke.log`
- `outputs/logs/cup-search-01-dex-smoke.log`

结果 JSON 中均记录：

```text
isaacsim = 5.1.0.0
isaaclab = 2.3.2.post1
torch = 2.7.0+cu128
simulation_device = cpu
robot_tensor_device = cpu
```

## 相机 renderer 阻塞项

为覆盖图像观测，执行了：

```bash
/home/ubuntu/Documents/sharpa/.venv_isaacsim/bin/python -m ruabench run \
  --task CUP-SEARCH-01-DEX --steps 20 --camera --width 320 --height 240 \
  --output outputs/sharpa_camera_smoke \
  2>&1 | tee outputs/logs/cup-search-01-dex-camera-20.log
```

仿真主进程能加载场景，但独立 renderer 在启动阶段崩溃：

- `outputs/sharpa_camera_smoke/result.json`：`infrastructure_error: RuntimeError: renderer disconnected`
- `outputs/sharpa_camera_smoke/failure.txt`
- `outputs/sharpa_camera_smoke/renderer/worker.log`
- `outputs/sharpa_camera_smoke/renderer/result.json`：`exitcode: -11`
- backtrace 位于 `librtx.scenedb.plugin.so`

这与 RUABench 任务配置解析或无相机物理链路无关；同一环境的无相机 Sharpa 运行已通过。根因具体是：独立 renderer 选择 Isaac Sim `5.1.0` 的 `isaaclab.python.headless.rendering.kit`，在启动 viewport/RTX Hydra SceneDB、尚未打开 RUABench USD stage 时，`librtx.scenedb.plugin.so` 的 `carbOnPluginStartup` 线程发生 `SIGSEGV`；日志显示 Driver `595.112.07`、Vulkan、RTX 5090、Ubuntu `26.04.0`。尝试 `headless.kit` 会绕过该段错误，但该 experience 不加载 RUABench 所需的 `omni.replicator`/viewport 相机扩展，因此不能作为原生相机修复。未修改 NVIDIA 驱动、Isaac Sim 二进制或外部 `sharpa` 文件，避免不可逆破坏；原生 RTX 相机仍需 Isaac Sim/驱动兼容版本或受支持的 Ubuntu 22.04/24.04 主机。

## Sharpa Wave01 真实视频交付

本次明确没有复制、转码、拼接或复用 `/home/ubuntu/Documents/sharpa/results/` 或其他目录中的任何视频/截图。采用方案二：先真实运行 RUABench PhysX，再对 RUABench 自己的 USD stage、FR3 mesh、Wave01 mesh、转台/杯子/球/桌面对象进行离屏 EGL 渲染。

原生相机排查：

- `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`：仍在 `librtx.scenedb.plugin.so!carbOnPluginStartup` 以 `SIGSEGV/-11` 退出。
- `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json`：同样退出；日志只保留 NVIDIA `gpu_0`，因此 AMD RADV 并行枚举不是唯一原因。
- `--/renderer/multiGpu/enabled=false`、`--/renderer/activeGpu=0`、禁用 DLSS/raytracing、Storm/Hydra 参数短测：仍在相同 RTX SceneDB 启动点崩溃。
- `headless.kit` 可以启动 PhysX，但不提供 RUABench 原生相机所需的 RTX/replicator 路径；因此没有冒充方案一成功。

真实 PhysX 运行命令（FR3 + Sharpa Wave01，200 步，内置原生关节目标驱动）：

```bash
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
export RUABENCH_USD_ASSETS=/home/ubuntu/Documents/RUABench/assets
export PYTHONPATH=/home/ubuntu/Documents/sharpa/.venv_isaacsim/lib/python3.11/site-packages
export RUABENCH_DEMO_MOTION=1
export RUABENCH_EXPORT_STAGE=/home/ubuntu/Documents/RUABench/outputs/sharpa_wave01_200step_render_motion_final/ruabench_stage.usda
/home/ubuntu/Documents/sharpa/.venv_isaacsim/bin/python -m ruabench run \
  --task CUP-SEARCH-01-DEX --steps 200 --no-camera \
  --output outputs/sharpa_wave01_200step_render_motion_final
```

该运行 `valid=true`、`physics_steps=200`，并导出本次运行的 `outputs/sharpa_wave01_200step_render_motion_final/ruabench_stage.usda`，同时记录 19 个控制时刻的 FR3/Wave01 link 世界位姿；FR3 关节与 Wave01 手指在每个 PhysX step 前由 RUABench 原生 articulation target 接口连续驱动。离屏渲染脚本为 `scripts/render_ruabench_usd_trajectory.py`，通过 Isaac USD API 读取本次 RUABench stage 与 RUABench robot assets，再用 EGL/OpenGL 按真实 link 位姿逐帧编码 H.264。

最终产物绝对路径：

- `/home/ubuntu/Documents/RUABench/outputs/videos/ruabench_sharpa_demo.mp4`
- `/home/ubuntu/Documents/RUABench/outputs/videos/keyframe_start.png`
- `/home/ubuntu/Documents/RUABench/outputs/videos/keyframe_mid.png`
- `/home/ubuntu/Documents/RUABench/outputs/videos/keyframe_end.png`

视频验证：`960x540`、`20/1 fps`、`19` 帧、约 `0.95 s`、H.264、`yuv420p`。三张关键帧 SHA-256 不同，且起始/中间/结束帧显示 FR3 姿态与 Wave01 手指连续变化。

## 运行时常见警告

日志中的以下警告不影响本次无相机 smoke test 的成功启动：

- PhysX `enable_external_forces_every_iteration` 未开启
- CPU simulation 下 collision filtering 自动功能受限
- AMD 集成 GPU 被 Isaac Sim 跳过，实际 Vulkan/CUDA GPU 为 RTX 5090
- 若干 MaterialX/MDLC 类型转换 warning
- `omni.isaac.dynamic_control` deprecated warning
- CPU performance profile 为 powersave

## 2026-12-21 深入复现：FR3 + Sharpa Grasp/Lift

### 环境与架构

- 干净环境共享已配置：`.venv-ruabench/lib/python3.11/site-packages/isaacsim_shared.pth` 唯一内容为 `/home/ubuntu/Documents/sharpa/.venv_isaacsim/lib/python3.11/site-packages`；没有修改 `/home/ubuntu/Documents/sharpa`。
- `fr3_sharpa.yaml` 使用 FR3 7-DoF 手臂和 Sharpa Wave01 22-DoF 手指，末端工具帧为 `right_hand_C_MC`，启用 compliant/tactile 状态；ARX5+Sharpa 使用同一 `_ruabench_common` 原语层，但 arm adapter、link6/tool-frame 和 cuRobo 配置不同。
- `policy/agent/rpent/robots/ruabench_fr3_sharpa` 将 `move_pose/move_delta` 映射为 FR3 末端目标，将 `set_hand/grasp_hand` 映射为 22 个手指关节目标；`ruabench_dual_arx5_sharpa` 复用同一手型语义并分别处理左右臂。
- `_ruabench_common/tools/primitives_bimanual.py` 提供 `open`、`pregrasp`、`pinch_pregrasp`、`pinch`、`power` 五类手型。FR3+Sharpa 使用 55° jaw calibration knots；`power` 是五指包络闭合，`pinch` 是拇指/食指/中指 tripod，且 `max_contact_force_n` 由 tactile stop 约束。
- `ruabench/env/planner/curobo` 负责末端 IK/path；native action controller 将 EE action 与 hand action 分离，并在 hand configuration 改变时拒绝仍在准备中的 IK request。因此实际闭环必须采用“预抓手型稳定→下降→闭合→保持/随动→独立抬升”的时序。
- tactile feedback 来自机器人 state 的 `tactile`、`hand_geometry`、`pinch_offset_from_tool_m`、`in_contact`、`total_force_n` 和 `active_fingers`；本次 policy 也记录了这些数据到 `outputs/videos/grasp_policy_trace.jsonl`。

### 本次脚本与运行

- 控制脚本：`scripts/run_sharpa_grasp.py`。
- 规划环境：`.venv-planner`，由 RUABench 官方 `scripts/install.sh planner` 安装 cuRobo；未重复安装 Isaac Sim。
- 最终真实 PhysX 运行：`outputs/grasp_physx_run25`，任务为官方 `CUP-SEARCH-01-DEX`，FR3+Sharpa，`--no-camera --enable-planner --planner-python .venv-planner/bin/python`，3700 个 PhysX steps，`18.5 s` 仿真。
- 离屏视频脚本：`scripts/render_grasp_video.py`，逐帧读取 `events.jsonl` 中的实体世界位姿、link poses 和触觉阶段，输出双视角视频。

### 真实测量结果（未通过硬性 Grasp & Lift 验收）

- 指标文件：`outputs/videos/grasp_metrics.json`。
- `cup0` 初始高度 `z0=0.846991 m`，最大观测高度 `zmax=0.852204 m`，真实 `Δz=0.005212 m`。
- 离桌阈值 `z0+0.06 m` 的连续步数为 `0`，因此 `Δz>=0.08 m` 和连续保持 30 steps 两项均为 `false`。
- tactile 真实最大力约 `14.23 N`，共 `71` 个 control steps 观测到接触；说明手指确实接触杯体/支撑区域，但杯子没有从转台稳定脱离。
- 失败根因是官方杯子与转台的支撑接触仍未被真实摩擦抓取打破，且异步 cuRobo EE 请求在随动→抬升切换处存在可恢复 `ik_no_solution`；没有使用瞬移、attach constraint 或修改 sharpa 资产作弊。

### 视频与关键帧

- 视频：`outputs/videos/ruabench_sharpa_grasp.mp4`。
- 关键帧：`outputs/videos/grasp_01_approach.png`、`outputs/videos/grasp_02_contact.png`、`outputs/videos/grasp_03_lift.png`、`outputs/videos/grasp_04_hold.png`。
- 程序检查结果：H.264、`1280x640`、`20 fps`、`180` 帧、`9.0 s`、`yuv420p`；四张 PNG 均为 `1280x640` 且非空白。
- 视频是基于真实 PhysX 位姿和触觉阶段的复现记录，但由于上述实测指标未达标，不能宣称已经完成“稳定抓起并抬起”验收。

## 2026-12-21 最终通过：W-U15-DEX FR3 + Sharpa Wave01

上一节记录的是早期 `CUP-SEARCH-01-DEX` 失败迭代；本节为最终验收结果，使用官方静态桌面任务 `W-U15-DEX` 的 `part0` 数字方块。未修改 `/home/ubuntu/Documents/sharpa/`，没有使用 attach/fixed joint/teleport，也没有复制外部视频或截图。

真实 PhysX 控制脚本：

- `scripts/run_sharpa_grasp.py`
- `scripts/run_planner_worker.sh`

运行采用 `--no-camera --enable-planner --planner-python scripts/run_planner_worker.sh --contact-sensor --tactile-feedback`。控制时序为手掌张开、预抓型稳定、末端接近、下降到物体、Sharpa Wave01 五指真实接触闭合、接触稳定、末端抬升并保持；手指使用 22-DoF `hand_abs` 目标，FR3 使用独立 `ee_abs` IK 目标。物体位姿来自 PhysX `events.jsonl`，不是控制脚本中的瞬移或约束绑定。

最终运行与离屏渲染：

- PhysX run：`outputs/grasp_wu15_run7/`
- 真实轨迹：`outputs/grasp_wu15_run7/env_0/events.jsonl`
- W-U15 USD 场景：`outputs/videos/wu15_fr3_sharpa_stage.usda`
- 指标脚本：`scripts/measure_grasp.py`
- 指标文件：`outputs/videos/grasp_metrics.json`
- USD Mesh EGL 渲染脚本：`scripts/render_ruabench_usd_trajectory.py`
- 场景导出脚本：`scripts/export_wu15_stage.py`

最终定量结果：

- `z0=0.81993395 m`，`max_z=1.01588130 m`，`delta_z_m=0.19594735 m`
- `max_continuous_steps_above_threshold=184`，阈值为 `z0+0.06 m`
- 抓握阶段掌心/指尖到物体的最大距离 `0.10024722 m < 0.15 m`
- tactile 接触 `26` 个控制步，峰值接触力 `51.266 N`
- `overall_pass=true`

最终视频与关键帧：

- `outputs/videos/ruabench_sharpa_grasp.mp4`
- `outputs/videos/grasp_01_approach.png`
- `outputs/videos/grasp_02_contact.png`
- `outputs/videos/grasp_03_lift.png`
- `outputs/videos/grasp_04_hold.png`

视频通过 `ffprobe` 核验为 H.264、`1280x640`、`20/1 fps`、`180` 帧、`9.0 s`、`yuv420p`。视频左右半屏分别为全局 3D USD Mesh 视角和 Sharpa Wave01 抓握近景；FR3 `fr3_link0` 至 `fr3_link7`、Sharpa 手掌/五指指节、工作台和任务方块均按真实轨迹世界位姿渲染。HUD 仅使用 ASCII 英文文本。

