# System 2：多模态决策 + 三相机感知桥 + HTTP 控制台

基于 `system0/` 两原语框架（`move_tcp` / `set_hand`）构建的高层人机交互层，零额外第三方依赖（复用 `system0/requirements.txt` + Python 3.12 标准库）。

## 核心特性
- **自动读取 CCS 配置**：只读加载 `~/.cc-switch/cc-switch.db` 中已配置的非 Gemini 模型供应商（支持 `codex` / `claude` / `dsh` / `openclaw`，涵盖 `openai-responses`、`openai-chat`、`anthropic-messages` 协议；严禁向前端或日志输出 API Key）；同时内置 **Manual Click** 人工鼠标标点模式。
- **双权限闸门**：
  - `request_review`（默认）：大模型输出标注与计划后，在前端叠加展示 2D/3D 结果，需人工点击 **Approve & Execute** 才触发机器人运动；
  - `full_access`：校验通过后自动提交给 `GeneralSystem0` 执行（全程仍支持一键 **STOP** 急停）。
- **三相机 RGB-D 闭环**：在 `system0/scene.py` 挂载 `cameras.json` 的 3 路标定本体相机（`head_cam`、`left_wrist_cam`、`right_wrist_cam`），拼出 `0~1000` 带刻度图，经 Mask Snap + 深度反投影 `pixel_to_3d` 转化为世界 3D 抓取/放置坐标系。

## 启动与测试

```sh
# 1. 运行单元测试（含 CCS 脱敏校验、3 相机接口、request_review / full_access 权限切换与急停）
uv run --offline --no-project --python 3.12 --with-requirements system0/requirements.txt \
  python -B -m unittest discover -s system2/tests -v

# 2. 启动 HTTP 控制台（Mac 与 Ubuntu 统一默认 http://127.0.0.1:8780，仅本机访问）
uv run --offline --no-project --python 3.12 --with-requirements system0/requirements.txt \
  python -B system2/server.py

# Ubuntu 无桌面环境只需加环境变量：
# MUJOCO_GL=egl uv run --no-project --python 3.12 --with-requirements system0/requirements.txt python -B system2/server.py
```
