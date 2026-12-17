"""YOLOv8 检测封装：惰性加载模型，返回按类计数 + 检测框 + 耗时 + 画框图（BGR）。"""
from __future__ import annotations

import threading
import time
from pathlib import Path

_MODEL = None
_LOCK = threading.Lock()


def get_model(weights: Path | str):
    """进程内单例：首次调用加载 Model/best.pt（CPU 上几十毫秒即可完成一次前向）。"""
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            from ultralytics import YOLO
            weights = Path(weights)
            if not weights.exists():
                raise FileNotFoundError(f"找不到 YOLO 权重：{weights}")
            _MODEL = YOLO(str(weights))
    return _MODEL


def predict(model, image_path: Path | str, conf: float = 0.25, imgsz: int = 640,
            device: str | None = None):
    """返回 (counts, detections, latency_ms, plotted_bgr)。

    device=None 时由 ultralytics 自动选择（有 GPU 用 GPU，否则 CPU）；
    服务器容器里没有 GPU，会自动走 CPU。
    """
    t0 = time.time()
    result = model.predict(source=str(image_path), imgsz=imgsz, conf=conf,
                           device=(device or None), verbose=False)[0]
    latency_ms = (time.time() - t0) * 1000.0

    names = result.names if isinstance(result.names, dict) else None
    counts: dict[str, int] = {}
    dets: list[dict] = []
    if result.boxes is not None and len(result.boxes):
        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        cls = result.boxes.cls.detach().cpu().numpy().astype(int)
        confs = result.boxes.conf.detach().cpu().numpy()
        for (x1, y1, x2, y2), c, p in zip(xyxy, cls, confs):
            name = (names.get(int(c), str(c)) if names else str(int(c)))
            counts[name] = counts.get(name, 0) + 1
            dets.append({
                "class_name": name,
                "confidence": round(float(p), 3),
                "bbox_xyxy": [round(float(x1), 1), round(float(y1), 1),
                              round(float(x2), 1), round(float(y2), 1)],
            })
    plotted = result.plot(line_width=2, conf=True)
    return counts, dets, latency_ms, plotted
