"""app.py —— 双方案并排对比演示页面（Gradio Web UI）

上传一张图片，页面同时给出：
    左：方案一 YOLOv8 的目标检测框图 + 框选结果
    右：方案二 Qwen3-VL-2B 的物品清单（VLM 原始 JSON + 按类计数）
    下：两套方案的逐类计数对照表（图片来自 COCO 数据集时还会显示人工标注 GT）、耗时、JSON 解析状态

用法：
    python Code/app.py               # 启动后浏览器打开 http://127.0.0.1:7860
    python Code/app.py --port 7861
    python Code/app.py --no-vlm      # 只跑 YOLO（VLM 加载慢时先用）

首次点击「开始对比」时会加载 Qwen3-VL-2B（约 8 秒），之后每张图约 3~4 秒。
需要：已完成训练（Model/best.pt）并下载过 VLM（python Code/compare.py --download-only）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# ---- 让 `python Code/app.py` 能直接 import 同目录模块 ----
sys.path.insert(0, str(Path(__file__).resolve().parent))

import model as M  # noqa: E402
import compare as C  # noqa: E402

# ---- 环境默认值（不设置的话 transformers 5 会联网拉 kernels；缓存统一放项目 .cache/）----
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("YOLO_CONFIG_DIR", str(M.ROOT / ".cache" / "ultralytics"))
os.environ.setdefault("HF_HOME", str(M.ROOT / ".cache" / "hf"))

# 全局懒加载（页面启动不卡，第一次点击才加载模型）
_STATE: dict = {"yolo": None, "vlm": None, "vlm_error": None}
APP_OUT = C.COMPARE_DIR / "app"

PROMPT_CHOICES = {
    "评测版（场景无关，推荐）": C.PROMPT_FILE,
    "桌面版（仅统计桌面物品）": C.PROMPT_FILE_DESK,
}


# ============================================================================
# 模型懒加载
# ============================================================================
def get_yolo():
    if _STATE["yolo"] is None:
        _STATE["yolo"] = M.load_trained_model()
    return _STATE["yolo"]


def get_vlm():
    if _STATE["vlm"] is None and _STATE["vlm_error"] is None:
        try:
            _STATE["vlm"] = C.VLMClient()
        except Exception as exc:  # noqa: BLE001
            _STATE["vlm_error"] = str(exc)
    return _STATE["vlm"]


def _find_gt(image_path: Path) -> dict[str, int]:
    """图片来自 Dataset 时找对应人工标注（GT），找到返回 {类: 数量}，否则返回 {}。"""
    for split in ("val", "test", "train"):
        label = M.DATASET_DIR / "labels" / split / f"{image_path.stem}.txt"
        if label.exists():
            return C.gt_counts(label, M.CLASS_NAMES)
    return {}


# ============================================================================
# 核心：给一张图，跑两套方案并返回（并排图路径, Markdown 详情）
# ============================================================================
def compare_ui(image_path: str | None, conf: float = 0.25,
               prompt_name: str = "评测版（场景无关，推荐）",
               use_vlm: bool = True):
    """Gradio 按钮回调。"""
    if not image_path:
        return None, "### 请先上传一张图片，或点下方示例图片。"

    image_path = Path(image_path)
    if not image_path.exists():
        return None, f"### 找不到图片：`{image_path}`"

    prompt_file = PROMPT_CHOICES.get(prompt_name, C.PROMPT_FILE)

    # ---- ① 方案一：YOLO ----
    t0 = time.time()
    yolo_model = get_yolo()
    yolo_cnt, yolo_ms, dets = C.yolo_predict(yolo_model, image_path, conf, 640, None)
    pred = yolo_model.predict(source=str(image_path), imgsz=640, conf=conf, device=None, verbose=False)[0]
    yolo_plot = pred.plot(line_width=2, conf=True)

    # ---- ② 方案二：Qwen3-VL ----
    vlm_cnt: dict[str, int] = {}
    vlm_raw, vlm_ms, parsed, dropped = "", 0.0, None, 0
    vlm_note = ""
    if use_vlm:
        vlm = get_vlm()
        if vlm is None:
            vlm_note = f"VLM 不可用：{_STATE['vlm_error'] or '未下载模型'}（先运行 python Code/compare.py --download-only）"
            use_vlm = False
        else:
            prompt = prompt_file.read_text(encoding="utf-8")
            vlm_raw, vlm_ms = vlm.count_items(image_path, prompt)
            parsed = C.parse_json_block(vlm_raw)
            vlm_cnt, dropped = C.vlm_to_counts(parsed, M.CLASS_NAMES)

    # ---- ③ 人工标注（仅数据集图片有）----
    gt = _find_gt(image_path)

    # ---- ④ 并排对比图 ----
    APP_OUT.mkdir(parents=True, exist_ok=True)
    out_img = APP_OUT / f"{image_path.stem}_compare.jpg"
    title = f"{image_path.name}  (conf={conf})"
    try:
        C.make_side_by_side(yolo_plot, vlm_cnt, yolo_cnt, gt, vlm_raw, out_img, title)
    except Exception as exc:  # noqa: BLE001
        print(f"[警告] 并排对比图生成失败：{exc}")
        out_img = None

    # ---- ⑤ Markdown 详情 ----
    classes = sorted(set(gt) | set(yolo_cnt) | set(vlm_cnt))
    md: list[str] = []
    md.append("### 逐类计数对照")
    md.append("")
    md.append("| 类别 | 人工标注 GT | YOLO | VLM |")
    md.append("|---|---|---|---|")
    for c in classes:
        g = gt.get(c) if gt else None
        v = vlm_cnt.get(c, 0) if use_vlm else "—"
        md.append(f"| {c} | {g if g is not None else '—'} | {yolo_cnt.get(c, 0)} | {v} |")
    gt_total = sum(gt.values()) if gt else None
    md.append(f"| **合计** | **{gt_total if gt_total is not None else '—'}** | "
              f"**{sum(yolo_cnt.values())}** | **{sum(vlm_cnt.values()) if use_vlm else '—'}** |")
    md.append("")
    md.append("### 运行信息")
    md.append("")
    md.append(f"- YOLO：`Model/best.pt`，conf={conf}，耗时 **{yolo_ms * 1000:.0f} ms**，检出 {len(dets)} 个框")
    if use_vlm:
        md.append(f"- VLM：`Qwen3-VL-2B-Instruct`，耗时 **{vlm_ms:.2f} s**，"
                  f"JSON 解析{'成功' if parsed is not None else '失败（输出被截断或格式异常）'}"
                  f"{f'，无法归类的条目 {dropped} 个' if dropped else ''}")
        if prompt_name == "桌面版（仅统计桌面物品）" and not gt:
            md.append("- 提示词：桌面版（只统计桌面上的物品；非桌面场景可能返回空清单）")
        else:
            md.append(f"- 提示词：{prompt_name}")
    elif vlm_note:
        md.append(f"- {vlm_note}")
    else:
        md.append("- 未运行 VLM（勾选「同时运行视觉大模型」可开启）")
    if gt:
        md.append(f"- 人工标注：来自 `Dataset/labels/`（共 {sum(gt.values())} 个实例）")
    else:
        md.append("- 人工标注：这张图不在 COCO 数据集中，无 GT")
    md.append("")
    if use_vlm and vlm_raw:
        md.append("### VLM 原始输出")
        md.append("")
        md.append("```json")
        md.append(vlm_raw[:1200])
        md.append("```")
    if not use_vlm and vlm_note:
        md.append(f"> ⚠️ {vlm_note}")
    md.append("")
    md.append(f"<sub>总耗时 {time.time() - t0:.1f}s · 结果图：`{out_img}`</sub>")
    return (str(out_img) if out_img else None), "\n".join(md)


# ============================================================================
# Gradio 界面
# ============================================================================
def build_demo():
    import gradio as gr

    examples = []
    for split in ("val", "test"):
        d = M.DATASET_DIR / "images" / split
        if d.is_dir():
            for p in sorted(d.glob("*.jpg"))[:2]:
                examples.append(str(p))

    with gr.Blocks(title="YOLO vs 视觉大模型 · 桌面物品清点对比", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🖼️ YOLO vs 视觉大模型 · 桌面物品清点对比\n"
            "上传一张图片，同一张图分别走两条链路：**方案一 YOLOv8 检测** 与 **方案二 Qwen3-VL-2B 零样本清点**，"
            "左边是 YOLO 画出的框，右边是 VLM 生成的物品清单，下方是逐类计数对照表。"
        )
        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(type="filepath", label="上传图片（或点下面的示例）", height=320)
                with gr.Row():
                    conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="YOLO 置信度阈值")
                    prompt_sel = gr.Radio(list(PROMPT_CHOICES), value=list(PROMPT_CHOICES)[0], label="VLM 提示词")
                use_vlm = gr.Checkbox(value=True, label="同时运行视觉大模型（Qwen3-VL-2B，首次约 8 秒加载，之后约 3~4 秒/张）")
                btn = gr.Button("🚀 开始对比", variant="primary", size="large")
                gr.Examples(examples=examples, inputs=img_in, label="示例图片（来自 Dataset 验证/测试集）")
            with gr.Column(scale=2):
                out_img = gr.Image(label="并排对比图（左：YOLO 检测框；右：VLM 结果面板 + 三方计数）", height=420)
                out_md = gr.Markdown(value="上传图片后点击「开始对比」")
        btn.click(compare_ui, inputs=[img_in, conf, prompt_sel, use_vlm], outputs=[out_img, out_md])
    return demo


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLO vs 视觉大模型 双方案对比页面")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=7860, help="端口")
    parser.add_argument("--no-vlm", action="store_true", default=False, help="只跑 YOLO，不加载 VLM")
    parser.add_argument("--open", action="store_true", default=True, help="启动后自动打开浏览器")
    parser.add_argument("--no-open", dest="open", action="store_false", help="不自动打开浏览器")
    parser.add_argument("--share", action="store_true", default=False, help="生成公网分享链接（需要网络）")
    args = parser.parse_args()

    if not (M.MODEL_DIR / "best.pt").exists():
        print(f"[警告] 找不到 {M.MODEL_DIR / 'best.pt'}，请先训练：python Code/train.py")
    if args.no_vlm:
        _STATE["vlm_error"] = "已用 --no-vlm 关闭"
    demo = build_demo()
    demo.launch(server_name=args.host, server_port=args.port, inbrowser=args.open,
                share=args.share, show_error=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
