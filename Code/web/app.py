"""Gradio 前端（三阶段 Web 版）：登录 → 上传/选示例 → 提交对比任务 → 轮询 → 展示结果。

它本身不跑模型，全部通过 HTTP 调 FastAPI 后端（JWT 鉴权 + 任务队列）：
    API_BASE      后端地址（容器里 http://api:8000；本地 http://127.0.0.1:8000）
    POLL_TIMEOUT  轮询等待上限（秒），默认 180；本地/容器 CPU 模型较慢时可调大

展示方式（v2：改用 Gradio 原生组件，不再拼 HTML）：
    1) 并排对比图 → 前端从后端的 /media/<文件> 取回图片字节，转成 PIL.Image 交给 **gr.Image** 组件渲染
       （Gradio 自己负责显示、缩放、全屏、下载；不依赖 nginx、不依赖相对路径、不受浏览器/组件差异影响）
    2) 逐类计数对照表 + 运行信息 + VLM 原始输出 → gr.Markdown
    3) 历史记录 → gr.Markdown
"""
from __future__ import annotations

import io
import os
import time
from pathlib import Path

import requests

API_BASE = os.environ.get("API_BASE", "http://127.0.0.1:8000").rstrip("/")
POLL_TIMEOUT = float(os.environ.get("POLL_TIMEOUT", "180"))

PROMPT_CHOICES = {
    "评测版（场景无关，推荐）": "coco",
    "桌面版（仅统计桌面物品）": "desk",
}


# ---------------------------------------------------------------------------
# 登录 / 注册 / 历史
# ---------------------------------------------------------------------------
def _auth(username: str, password: str, mode: str):
    username = (username or "").strip()
    if not username or not password:
        return "", "❌ 请输入用户名和密码", "（未登录）"
    try:
        r = requests.post(f"{API_BASE}/api/auth/{mode}",
                          json={"username": username, "password": password}, timeout=15)
    except Exception as exc:  # noqa: BLE001
        return "", f"❌ 无法连接后端 API（{API_BASE}）：{exc}", "（未登录）"
    try:
        data = r.json()
    except Exception:  # noqa: BLE001
        data = {"detail": r.text[:200]}
    if r.status_code >= 400:
        return "", f"❌ {data.get('detail', r.text[:200])}", "（未登录）"
    token = data["access_token"]
    tip = "✅ 登录成功" if mode == "login" else "✅ 注册成功并已登录"
    return token, f"{tip}：**{data.get('username', username)}**", _history_md(token)


def do_login(username: str, password: str):
    return _auth(username, password, "login")


def do_register(username: str, password: str):
    return _auth(username, password, "register")


def refresh_history(token: str):
    return _history_md(token)


def _history_md(token: str) -> str:
    if not token:
        return "（登录后显示历史记录）"
    try:
        r = requests.get(f"{API_BASE}/api/tasks",
                         headers={"Authorization": f"Bearer {token}"}, timeout=15)
        if r.status_code >= 400:
            return f"读取历史失败：{r.status_code}"
        items = r.json().get("tasks", [])
    except Exception as exc:  # noqa: BLE001
        return f"读取历史失败：{exc}"
    if not items:
        return "暂无历史记录。"
    lines = ["| 时间(UTC) | 图片 | 状态 | GT | YOLO | VLM | 任务ID |", "|---|---|---|---|---|---|---|"]
    for t in items:
        s = t.get("summary") or {}
        lines.append("| {time} | {name} | {status} | {gt} | {y} | {v} | `{id}` |".format(
            time=(t.get("created_at") or "")[:19].replace("T", " "),
            name=t.get("filename", ""),
            status=t.get("status", ""),
            gt=s.get("gt_total", "—"),
            y=s.get("yolo_total", "—"),
            v=s.get("vlm_total", "—"),
            id=t.get("id", ""),
        ))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 结果渲染
# ---------------------------------------------------------------------------
def _fetch_image(result: dict):
    """从后端 /media/ 取并排对比图，返回 PIL.Image；取不到就返回 None（不抛异常）。"""
    name = result.get("side_image") or result.get("yolo_image")
    if not name:
        return None
    try:
        r = requests.get(f"{API_BASE}/media/{name}", timeout=25)
        if r.status_code != 200 or not r.content:
            return None
        from PIL import Image
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:  # noqa: BLE001
        return None


def _render_md(result: dict) -> str:
    gt = (result.get("gt") or {}).get("counts") or {}
    gt_ok = bool((result.get("gt") or {}).get("available"))
    yolo = (result.get("yolo") or {}).get("counts") or {}
    vlm_info = result.get("vlm") or {}
    vlm = vlm_info.get("counts") or {}
    vlm_err = vlm_info.get("error")
    classes = sorted(set(gt) | set(yolo) | set(vlm))
    md: list[str] = ["### 逐类计数对照", ""]
    md.append("| 类别 | GT | YOLO | VLM |" + (" 一致" if gt_ok else ""))
    md.append("|---|---|---|---|---|")
    for c in classes:
        g = gt.get(c) if gt_ok else None
        vv = "失败" if vlm_err else vlm.get(c, 0)
        gs = g if g is not None else "—"
        flag = ""
        if gt_ok:
            ok = (yolo.get(c, 0) == (g or 0)) and (vlm.get(c, 0) == (g or 0))
            flag = "✅" if ok else "⚠️"
        md.append(f"| {c} | {gs} | {yolo.get(c, 0)} | {vv} | {flag}")
    gt_total = sum(gt.values()) if gt_ok else None
    md.append(f"| **合计** | **{gt_total if gt_total is not None else '—'}** | "
              f"**{sum(yolo.values())}** | **{'失败' if vlm_err else sum(vlm.values())}** | |")
    md.append("")
    md.append("### 运行信息")
    md.append("")
    md.append(f"- 任务 ID：`{result.get('task_id', '')}` · 图片：`{result.get('filename', '')}` · 阈值 conf={result.get('conf')}")
    md.append(f"- 方案一 YOLOv8：**{result['yolo']['latency_ms']:.0f} ms**，检出 {len(result['yolo'].get('detections', []))} 个框，"
              f"设备 {result['yolo'].get('device', 'auto')}")
    if vlm_err:
        md.append(f"- 方案二 VLM：❌ 调用失败（{vlm_err}）")
    else:
        md.append(f"- 方案二 VLM：**{vlm_info.get('latency_ms', 0):.0f} ms**，模型 `{vlm_info.get('model', '')}`，"
                  f"JSON 解析{'成功' if vlm_info.get('json_ok') else '失败'}"
                  f"{'，未归类条目 %d' % vlm_info.get('unmapped', 0) if vlm_info.get('unmapped') else ''}")
    md.append(f"- 提示词：{result.get('prompt')}（coco=评测版场景无关 / desk=桌面版）· "
              f"人工标注：{'有（Dataset 标注）' if gt_ok else '无（上传图片不在数据集中）'}")
    md.append(f"- 总耗时：{result.get('total_ms', 0):.0f} ms")
    raw = (vlm_info.get("raw") or "").strip()
    if raw and not vlm_err:
        md.append("")
        md.append("### VLM 原始输出")
        md.append("")
        md.append("```json")
        md.append(raw[:2000])
        md.append("```")
    return "\n".join(md)


# ---------------------------------------------------------------------------
# 提交 + 轮询
# ---------------------------------------------------------------------------
def run_compare(token: str, upload_path: str | None, sample_name: str | None,
                conf: float, prompt_label: str):
    """Gradio generator：先给「已提交/处理中」状态，最终返回 (PIL 并排图, Markdown, 历史)。

    注意：图片直接用 PIL.Image 返回给 gr.Image 组件（不拼 HTML），确保本机与容器里都能显示。
    """
    if not token:
        yield None, "### ⚠️ 请先在左侧登录（演示账号：demo / demo123456，或点「注册」）", _history_md("")
        return
    prompt_key = PROMPT_CHOICES.get(prompt_label, "coco")
    headers = {"Authorization": f"Bearer {token}"}
    data = {"conf": str(conf), "prompt": prompt_key}
    try:
        if upload_path:
            with open(upload_path, "rb") as f:
                r = requests.post(f"{API_BASE}/api/compare", headers=headers, data=data,
                                  files={"file": (Path(upload_path).name, f, "application/octet-stream")},
                                  timeout=60)
        elif sample_name:
            data["sample"] = sample_name
            r = requests.post(f"{API_BASE}/api/compare", headers=headers, data=data, timeout=60)
        else:
            yield None, "### ⚠️ 请上传一张图片，或从下拉框选一张数据集示例图片", _history_md(token)
            return
    except Exception as exc:  # noqa: BLE001
        yield None, f"### ❌ 提交任务失败：{exc}", _history_md(token)
        return

    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text[:300])
        except Exception:  # noqa: BLE001
            detail = r.text[:300]
        yield None, f"### ❌ 提交失败（{r.status_code}）：{detail}", _history_md(token)
        return
    body = r.json()
    task_id = body["task_id"]
    yield None, f"### ⏳ 任务已提交（`{task_id}`，队列模式 `{body.get('queue_mode')}`），处理中…", _history_md(token)

    t0 = time.time()
    task = None
    while time.time() - t0 < POLL_TIMEOUT:
        time.sleep(1.0)
        try:
            q = requests.get(f"{API_BASE}/api/tasks/{task_id}", headers=headers, timeout=15)
            if q.status_code == 200:
                task = q.json()
                if task.get("status") in ("done", "failed"):
                    break
            elif q.status_code == 401:
                yield None, "### ❌ 登录已过期，请重新登录", _history_md(token)
                return
        except Exception:  # noqa: BLE001
            pass
        if int(time.time() - t0) % 3 == 0:
            yield None, f"### ⏳ 处理中…（{time.time() - t0:.0f}s，任务 `{task_id}`）", _history_md(token)

    if task is None:
        yield None, f"### ❌ 等待任务超时（{POLL_TIMEOUT:.0f}s），请稍后刷新历史查看 `{task_id}`", _history_md(token)
        return
    if task.get("status") == "failed":
        yield None, f"### ❌ 任务失败：{task.get('error')}", _history_md(token)
        return
    result = task.get("result")
    if not result:
        yield None, "### ❌ 任务完成但结果为空", _history_md(token)
        return

    img = _fetch_image(result)
    md = _render_md(result)
    if img is None:
        md += "\n\n> ⚠️ 并排对比图加载失败（后端 `/media/` 没有返回图片），文字结果在上面。"
    yield img, md, _history_md(token)


# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------
def fetch_samples(retries: int = 20) -> list[str]:
    for _ in range(retries):
        try:
            r = requests.get(f"{API_BASE}/api/samples", timeout=5)
            if r.ok:
                return r.json().get("samples", [])
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    return []


def build_demo(samples: list[str] | None = None):
    import gradio as gr

    samples = samples if samples is not None else fetch_samples()
    with gr.Blocks(title="YOLO vs 视觉大模型 · 双方案对比（三阶段 Web 版）") as demo:
        gr.Markdown(
            "# 🖼️ YOLO vs 视觉大模型 · 桌面物品清点（三阶段 Web 版）\n"
            "登录后输入同一张图片：**方案一 YOLOv8 检测** 与 **方案二 视觉大模型清点** 并排对比，"
            "结果自动入库，可查历史记录。首次登录可用演示账号 `demo / demo123456`，或点「注册」创建自己的账号。"
        )
        token_state = gr.State("")
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### ① 登录 / 注册")
                username_in = gr.Textbox(label="用户名", placeholder="3~32 位字母/数字/下划线/中文")
                password_in = gr.Textbox(label="密码", type="password", placeholder="至少 6 位")
                with gr.Row():
                    login_btn = gr.Button("登录", variant="secondary")
                    register_btn = gr.Button("注册新账号")
                auth_md = gr.Markdown("（未登录）")
            with gr.Column(scale=2):
                gr.Markdown("### ② 选择图片并开始对比")
                with gr.Row():
                    img_in = gr.Image(type="filepath", label="上传图片（或选右边示例）", height=230)
                    sample_in = gr.Dropdown(choices=samples, value=None, label="示例图片（Dataset val）")
                with gr.Row():
                    conf_in = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="YOLO 置信度阈值")
                    prompt_in = gr.Radio(list(PROMPT_CHOICES.keys()), value=list(PROMPT_CHOICES)[0], label="VLM 提示词")
                run_btn = gr.Button("🚀 开始对比", variant="primary", size="large")
                status_md = gr.Markdown("上传图片或选示例后点击「开始对比」")

        with gr.Row():
            with gr.Column(scale=2):
                result_img = gr.Image(
                    type="pil",
                    label="并排对比图（左：YOLO 检测框；右：VLM 结果面板）",
                    height=560, interactive=False,
                )
                result_md = gr.Markdown("")
            with gr.Column(scale=1):
                gr.Markdown(
                    "### ③ 看图说明\n"
                    "- 左侧大图：**YOLO 检测框**（框上带类别与置信度）\n"
                    "- 右侧面板：**VLM 清单**（逐类计数、GT 对照、原始输出）\n"
                    "- 图片可全屏 / 下载（鼠标移到图片上，右上角按钮）\n"
                    "- 本机直跑：VLM = 本地 Qwen3-VL-2B（约 3~5 秒/张）\n"
                    "- 提交后请看上方状态提示，处理中会显示秒数"
                )
        with gr.Row():
            with gr.Column():
                gr.Markdown("### ④ 历史记录（当前用户最近 20 条）")
                hist_btn = gr.Button("刷新历史", size="sm")
                hist_md = gr.Markdown("（登录后显示历史记录）")

        login_btn.click(do_login, inputs=[username_in, password_in],
                        outputs=[token_state, auth_md, hist_md])
        register_btn.click(do_register, inputs=[username_in, password_in],
                           outputs=[token_state, auth_md, hist_md])
        hist_btn.click(refresh_history, inputs=[token_state], outputs=[hist_md])
        run_btn.click(run_compare, inputs=[token_state, img_in, sample_in, conf_in, prompt_in],
                      outputs=[result_img, result_md, hist_md])
    return demo


def main() -> int:
    import gradio as gr  # noqa: F401  (确保安装)

    port = int(os.environ.get("PORT", "7860"))
    host = os.environ.get("HOST", "0.0.0.0")
    demo = build_demo()
    demo.launch(server_name=host, server_port=port, inbrowser=False, show_error=True,
                theme=gr.themes.Soft())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
