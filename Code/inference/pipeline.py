"""单张图的完整推理流程：YOLO 检测 → VLM（API）清点 → 与 GT 对比 → 保存图片与结果字典。"""
from __future__ import annotations

import time
from pathlib import Path

from . import yolo_engine
from .common import (find_gt_label, gt_counts, parse_json_block,
                     side_by_side_metrics, vlm_to_counts)
from .render import make_side_by_side
from .vlm_api import VlmApiClient


def _save_bgr(bgr, path: Path) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(bgr[:, :, ::-1]).save(str(path), quality=90)


def run_compare(image_path: Path | str, task_id: str, conf: float, prompt_text: str,
                prompt_key: str, class_names: list[str], settings) -> dict:
    """执行一次对比，返回可 JSON 序列化的结果字典（写库 + 给前端展示）。"""
    image_path = Path(image_path)
    results_dir = Path(settings.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # ---- 方案一：YOLO（本地 CPU/GPU）----
    model = yolo_engine.get_model(settings.yolo_weights)
    yolo_cnt, dets, yolo_ms, plotted = yolo_engine.predict(
        model, image_path, conf=conf, imgsz=settings.yolo_imgsz, device=settings.yolo_device)

    # ---- 方案二：VLM（OpenAI 兼容 API）----
    vlm = VlmApiClient(settings.vlm_base_url, settings.vlm_api_key, settings.vlm_model,
                       image_format=settings.vlm_image_format, timeout=settings.vlm_timeout,
                       max_tokens=settings.vlm_max_tokens)
    vlm_raw, vlm_ms, vlm_err = vlm.count_items(image_path, prompt_text)
    parsed = parse_json_block(vlm_raw) if vlm_err is None else None
    vlm_cnt, unmapped = vlm_to_counts(parsed, class_names)

    # ---- 人工标注（图片来自 Dataset 时才有）----
    # 上传的图片存成 "{task_id}_{原stem}{ext}"：先按当前 stem 找，找不到再去掉 task_id 前缀找一次
    label = find_gt_label(image_path.stem, settings.dataset_dir)
    prefix = f"{task_id}_"
    if label is None and image_path.stem.startswith(prefix):
        label = find_gt_label(image_path.stem[len(prefix):], settings.dataset_dir)
    gt = gt_counts(label, class_names) if label else {}
    metrics = side_by_side_metrics(gt, yolo_cnt, vlm_cnt)
    total_ms = (time.time() - t_all) * 1000.0

    # ---- 保存图片 ----
    yolo_img_name = f"{task_id}_yolo.jpg"
    side_img_name = f"{task_id}_side.jpg"
    _save_bgr(plotted, results_dir / yolo_img_name)
    try:
        make_side_by_side(plotted, vlm_cnt, yolo_cnt, gt, vlm_raw, results_dir / side_img_name,
                          title=image_path.name, vlm_error=vlm_err, total_ms=total_ms)
    except Exception as exc:  # noqa: BLE001
        # 绘图失败不影响结果返回
        print(f"[warn] side-by-side render failed: {exc}")
        side_img_name = None

    return {
        "task_id": task_id,
        "filename": image_path.name,
        "conf": conf,
        "prompt": prompt_key,
        "gt": {"counts": gt, "total": sum(gt.values()), "available": bool(label)},
        "yolo": {"counts": yolo_cnt, "total": sum(yolo_cnt.values()),
                 "latency_ms": round(yolo_ms, 1), "detections": dets,
                 "device": getattr(settings, "yolo_device", "") or "auto"},
        "vlm": {"counts": vlm_cnt, "total": sum(vlm_cnt.values()),
                "latency_ms": round(vlm_ms, 1), "json_ok": parsed is not None,
                "raw": vlm_raw[:4000], "error": vlm_err, "model": settings.vlm_model,
                "unmapped": unmapped},
        "metrics": metrics,
        "side_image": side_img_name,
        "yolo_image": yolo_img_name,
        "total_ms": round(total_ms, 1),
    }
