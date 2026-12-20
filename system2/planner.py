"""System 2 VLM planner calling CCS-configured providers with 3-camera annotated grids."""

from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.request

from ccs_config import CCSProvider


SYSTEM_PROMPT = """你是智元 G1 双臂机器人 + 睿研 RY-H5 灵巧手的 System 2 高层视觉决策大脑。
你会收到一张拼接了 3 路本体相机的带刻度图，每张图各自使用独立归一化坐标系 [x, y] ∈ [0, 1000]：
- `head_cam`（上方全景）：全局桌面与双臂视角，用于选择左/右手、确认放置空地（`place_target`）。
- `left_wrist_cam`（左下）：左手腕部近景。
- `right_wrist_cam`（右下）：右手腕部近景，分辨率高、细节清晰，用于对目标物体标出高精度 2D 关键点。

底层 System 0 只提供两个与任务无关的通用控制原语：`move_tcp()` 和 `set_hand()`（基于每指 8 点法向力闭环与梯形丝杆 6 通道速度限制，无腕力传感器、无物体真值）。

请严格输出**纯 JSON**（不要 Markdown 代码块外的多余文字），格式如下：
{
  "reasoning": "简明中文物理解释（1-3句，说明抓点位置与重心/操作策略）",
  "arm": "right",
  "action_mode": "stand_upright" | "pick_and_place",
  "keypoints": {
    "object_head": {"cam": "right_wrist_cam", "xy": [x, y]},
    "grasp_point": {"cam": "right_wrist_cam", "xy": [x, y]},
    "object_tip":  {"cam": "right_wrist_cam", "xy": [x, y]},
    "place_target": {"cam": "head_cam", "xy": [x, y]}
  },
  "mask_snap": true,
  "params": {
    "lift_height_m": 0.165,
    "release_finger": "middle",
    "pivot_hold_s": 1.5,
    "grasp_forces_N": [5.5, 4.2, 2.6],
    "pivot_forces_N": [1.15, 1.15, 2.0]
  }
}

物理要求：
1. 若任务是把平放的螺栓/钉子竖立在桌面（`stand_upright`），请把 `grasp_point` 选在**质心偏尾端一侧**（距螺帽约 55%~72% 处的螺杆中轴），这样抬起后松开 `middle` 指、留拇指/食指轻夹时，较重的螺帽才能在重力作用下稳稳向下垂。
2. 所有 `[x, y]` 必须严格落在 `[0, 1000]` 范围内，且 `cam` 必须为 `head_cam`、`left_wrist_cam` 或 `right_wrist_cam`。
"""


def _extract_json(text: str) -> dict:
    text = text.strip()
    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Planner output must be a JSON object")
    return data


def validate_plan(plan: dict) -> dict:
    """Validate and normalize a System 2 decision payload."""
    if not isinstance(plan, dict):
        raise ValueError("Plan must be a dict")
    arm = str(plan.get("arm", "right")).lower()
    if arm not in ("right", "left"):
        raise ValueError(f"Unsupported arm: {arm}")
    action_mode = str(plan.get("action_mode", "stand_upright"))
    if action_mode not in ("stand_upright", "pick_and_place"):
        raise ValueError(f"Unsupported action_mode: {action_mode}")

    kps = plan.get("keypoints")
    if not isinstance(kps, dict):
        raise ValueError("Plan missing 'keypoints' dict")
    required = ("object_head", "grasp_point", "object_tip", "place_target")
    valid_cams = {"head_cam", "left_wrist_cam", "right_wrist_cam"}
    norm_kps = {}
    for name in required:
        item = kps.get(name)
        if not isinstance(item, dict):
            raise ValueError(f"Missing keypoint '{name}'")
        cam = str(item.get("cam", ""))
        xy = item.get("xy")
        if cam not in valid_cams:
            raise ValueError(f"Invalid camera '{cam}' for keypoint '{name}'")
        if not isinstance(xy, (list, tuple)) or len(xy) != 2:
            raise ValueError(f"Invalid xy for keypoint '{name}'")
        x, y = float(xy[0]), float(xy[1])
        if not (0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0):
            raise ValueError(f"Keypoint '{name}' out of [0,1000]: {[x, y]}")
        norm_kps[name] = {"cam": cam, "xy": [round(x, 1), round(y, 1)]}

    raw_params = plan.get("params") if isinstance(plan.get("params"), dict) else {}
    lift_h = float(raw_params.get("lift_height_m", 0.165))
    lift_h = max(0.10, min(0.24, lift_h))
    pivot_hold = float(raw_params.get("pivot_hold_s", 1.5))
    pivot_hold = max(0.4, min(3.0, pivot_hold))
    grasp_f = raw_params.get("grasp_forces_N", [5.5, 4.2, 2.6])
    pivot_f = raw_params.get("pivot_forces_N", [1.15, 1.15, 2.0])
    if not (isinstance(grasp_f, list) and len(grasp_f) == 3):
        grasp_f = [5.5, 4.2, 2.6]
    if not (isinstance(pivot_f, list) and len(pivot_f) == 3):
        pivot_f = [1.15, 1.15, 2.0]
    grasp_f = [max(0.5, min(10.0, float(v))) for v in grasp_f]
    pivot_f = [max(0.4, min(5.0, float(v))) for v in pivot_f]

    return {
        "reasoning": str(plan.get("reasoning", "")),
        "arm": arm,
        "action_mode": action_mode,
        "keypoints": norm_kps,
        "mask_snap": bool(plan.get("mask_snap", True)),
        "params": {
            "lift_height_m": lift_h,
            "release_finger": raw_params.get("release_finger", "middle"),
            "pivot_hold_s": pivot_hold,
            "grasp_forces_N": grasp_f,
            "pivot_forces_N": pivot_f,
        },
    }


def _call_openai_responses(
    provider: CCSProvider, model: str, user_prompt: str, png_bytes: bytes, timeout_s: float
) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    url = provider.base_url.rstrip("/")
    if not url.endswith("/responses"):
        url = url + "/responses"
    payload = {
        "model": model,
        "instructions": SYSTEM_PROMPT,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": user_prompt},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"},
                ],
            }
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {provider.api_key}",
        **provider.headers,
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    if isinstance(body.get("output_text"), str) and body["output_text"].strip():
        return body["output_text"]
    chunks = []
    for item in body.get("output", []):
        if not isinstance(item, dict):
            continue
        for c in item.get("content", []):
            if isinstance(c, dict) and isinstance(c.get("text"), str):
                chunks.append(c["text"])
    return "\n".join(chunks)


def _call_openai_chat(
    provider: CCSProvider, model: str, user_prompt: str, png_bytes: bytes, timeout_s: float
) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    url = provider.base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            },
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {provider.api_key}",
        **provider.headers,
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def _call_anthropic(
    provider: CCSProvider, model: str, user_prompt: str, png_bytes: bytes, timeout_s: float
) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    base = provider.base_url.rstrip("/")
    if base.endswith("/v1/messages"):
        url = base
    elif base.endswith("/v1"):
        url = base + "/messages"
    else:
        url = base + "/v1/messages"
    payload = {
        "model": model,
        "max_tokens": 1024,
        "system": SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": b64,
                        },
                    },
                    {"type": "text", "text": user_prompt},
                ],
            }
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "x-api-key": provider.api_key,
        "Authorization": f"Bearer {provider.api_key}",
        "anthropic-version": "2023-06-01",
        **provider.headers,
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    chunks = [
        c.get("text", "")
        for c in body.get("content", [])
        if isinstance(c, dict) and c.get("type") == "text"
    ]
    return "\n".join(chunks)


def query_vlm_plan(
    provider: CCSProvider,
    user_prompt: str,
    png_bytes: bytes,
    *,
    model_override: str | None = None,
    timeout_s: float = 90.0,
) -> dict:
    """Call the selected CCS provider and return validated plan + timing metadata."""
    model = (model_override or provider.model).strip()
    t0 = time.perf_counter()
    try:
        if provider.api_format == "openai-responses":
            raw_text = _call_openai_responses(provider, model, user_prompt, png_bytes, timeout_s)
        elif provider.api_format == "anthropic-messages":
            raw_text = _call_anthropic(provider, model, user_prompt, png_bytes, timeout_s)
        else:
            raw_text = _call_openai_chat(provider, model, user_prompt, png_bytes, timeout_s)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"CCS provider HTTP {exc.code}: {err_body}") from exc
    elapsed_s = round(time.perf_counter() - t0, 2)
    parsed = _extract_json(raw_text)
    plan = validate_plan(parsed)
    return {
        "plan": plan,
        "raw_text": raw_text,
        "elapsed_s": elapsed_s,
        "provider_id": provider.id,
        "provider_name": provider.name,
        "model": model,
    }
