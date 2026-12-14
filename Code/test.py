"""test.py —— 加载训练好的权重，传图片路径，返回一张画好检测框的图片

用法（最常用）：
    python Code/test.py --source D:\\photos\\desk.jpg
    python Code/test.py --source D:\\photos\\desk.jpg --conf 0.3 --show
    python Code/test.py --source D:\\photos\\            # 整个目录批量
    python Code/test.py --source 0                       # 调用摄像头（按 q 退出）
    python Code/test.py --source demo.mp4                # 视频

输出：
    Results/predict/<图片名>_pred.jpg    画好框的图片（这就是「返回的框图」）
    Results/predict/<图片名>_pred.json   每个框的类别/置信度/坐标 + 各类别计数

在别的 Python 代码里直接调用：
    from test import predict_image
    info = predict_image(r"D:\\photos\\desk.jpg")
    print(info["image"], info["counts"])   # 框图路径 + {'cup': 2, 'book': 1}
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _draw_count_panel(img, counts: dict[str, int], total: int):
    """在图片左上角写一块「物品清点」文字面板（给考核的并排对比当素材）。"""
    import cv2

    lines = [f"total: {total}"] + [f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1])]
    pad, line_h, font = 8, 26, cv2.FONT_HERSHEY_SIMPLEX
    width = max(len(s) for s in lines) * 13 + pad * 2
    height = len(lines) * line_h + pad * 2
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, dst=img)
    for i, text in enumerate(lines):
        color = (0, 255, 255) if i == 0 else (255, 255, 255)
        cv2.putText(img, text, (pad, pad + (i + 1) * line_h - 7), font, 0.62, color, 1, cv2.LINE_AA)
    return img


def _extract_detections(result, names: dict) -> list[dict]:
    """把 Ultralytics 的 Results 转成可序列化的检测列表。"""
    dets: list[dict] = []
    if result.boxes is None or len(result.boxes) == 0:
        return dets
    xyxy = result.boxes.xyxy.detach().cpu().numpy()
    cls = result.boxes.cls.detach().cpu().numpy().astype(int)
    conf = result.boxes.conf.detach().cpu().numpy()
    for (x1, y1, x2, y2), c, p in zip(xyxy, cls, conf):
        dets.append({
            "class_id": int(c),
            "class_name": names.get(int(c), str(c)),
            "confidence": round(float(p), 4),
            "bbox_xyxy": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
        })
    return dets


def predict_image(
    source: str | Path,
    weights: str | Path | None = None,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    device: str | None = None,
    save_dir: str | Path | None = None,
    show_counts: bool = True,
    annotate_counts: bool = True,
) -> dict:
    """对单张图片做检测，返回画好框的图片路径、检测框和各类别计数。

    Args:
        source:   图片路径
        weights:  权重文件，默认 Model/best.pt
        conf/iou: 置信度 / NMS IoU 阈值
        imgsz:    推理尺寸
        device:   设备（"0" / "cpu" / None 自动）
        save_dir: 输出目录，默认 Results/predict
        show_counts: 是否在终端打印各类别数量
        annotate_counts: 是否把清点结果画到图片左上角

    Returns:
        {"image": 框图路径, "json": 结果文件路径, "counts": {类名: 数量}, "total": 总数, "detections": [...]}
    """
    import cv2

    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"找不到图片：{source}")

    model = M.load_trained_model(weights)
    save_dir = Path(save_dir) if save_dir else M.RESULTS_DIR / "predict"
    save_dir.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=str(source), imgsz=imgsz, conf=conf, iou=iou,
        device=device, verbose=False,
    )
    result = results[0]
    names = result.names if isinstance(result.names, dict) else M.CLASS_NAMES

    detections = _extract_detections(result, names)
    counts = dict(Counter(d["class_name"] for d in detections))

    # 画框：Ultralytics 的 plot() 返回 BGR ndarray
    plotted = result.plot(labels=True, conf=True, line_width=2)
    if annotate_counts:
        plotted = _draw_count_panel(plotted, counts, len(detections))

    out_img = save_dir / f"{source.stem}_pred.jpg"
    cv2.imwrite(str(out_img), plotted)

    out_json = save_dir / f"{source.stem}_pred.json"
    payload = {
        "source": str(source),
        "weights": str(weights or (M.MODEL_DIR / "best.pt")),
        "conf_threshold": conf,
        "iou_threshold": iou,
        "imgsz": imgsz,
        "total": len(detections),
        "counts": counts,
        "detections": detections,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if show_counts:
        print(f"\n图片   : {source}")
        print(f"框图   : {out_img}")
        print(f"结果   : {out_json}")
        print(f"共检出 : {len(detections)} 个目标")
        if counts:
            for name, n in sorted(counts.items(), key=lambda x: -x[1]):
                print(f"    {name:<14s} {n}")
        else:
            print("    （没有检测到目标，可尝试降低 --conf）")

    if show_counts:
        print()  # 留空行
    payload["image"] = str(out_img)
    payload["json"] = str(out_json)
    return payload


# ===========================================================================
# 命令行入口
# ===========================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="用训练好的 YOLOv8 权重做推理，输出画好框的图片")
    p.add_argument("--source", type=str, required=True,
                   help="图片路径 / 图片目录 / 视频路径 / 摄像头编号(0)")
    p.add_argument("--weights", type=str, default=str(M.MODEL_DIR / "best.pt"),
                   help="权重文件，默认 Model/best.pt")
    p.add_argument("--conf", type=float, default=0.25, help="置信度阈值，默认 0.25")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值，默认 0.45")
    p.add_argument("--imgsz", type=int, default=640, help="推理尺寸，默认 640")
    p.add_argument("--device", type=str, default="", help="设备，如 0 / cpu；留空自动")
    p.add_argument("--save-dir", type=str, default=str(M.RESULTS_DIR / "predict"),
                   help="输出目录，默认 Results/predict")
    p.add_argument("--show", action="store_true", help="推理完成后用系统看图软件打开结果")
    p.add_argument("--no-counts", action="store_true", help="不在图片上绘制清点面板")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = args.device.strip() or None
    source = Path(args.source)

    # ---- 单张图片：走 predict_image，返回框图 ----
    if source.is_file() and source.suffix.lower() in IMAGE_EXTS:
        info = predict_image(
            source, weights=args.weights, conf=args.conf, iou=args.iou,
            imgsz=args.imgsz, device=device, save_dir=args.save_dir,
            annotate_counts=not args.no_counts,
        )
        if args.show:
            try:
                import os
                os.startfile(info["image"])  # type: ignore[attr-defined]
            except Exception as exc:  # noqa: BLE001
                print(f"[警告] 无法自动打开图片：{exc}")
        return 0

    # ---- 目录：批量逐张处理 ----
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not files:
            print(f"[错误] 目录里没有图片：{source}")
            return 1
        print(f"[批量] 共 {len(files)} 张图片")
        total = 0
        for f in files:
            info = predict_image(f, weights=args.weights, conf=args.conf, iou=args.iou,
                                 imgsz=args.imgsz, device=device, save_dir=args.save_dir,
                                 show_counts=False, annotate_counts=not args.no_counts)
            total += info["total"]
            print(f"  {f.name:<32s} -> {Path(info['image']).name}  ({info['total']} 个目标)")
        print(f"\n[批量] 完成，共检出 {total} 个目标，结果在 {args.save_dir}")
        return 0

    # ---- 视频 / 摄像头：交给 Ultralytics 直接写视频 ----
    model = M.load_trained_model(args.weights)
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[视频/摄像头] 源：{args.source}（摄像头窗口按 q 退出）")
    model.predict(
        source=args.source, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
        device=device, save=True, project=str(out_dir), name="video", exist_ok=True,
        show=args.source.isdigit(), line_width=2,
    )
    print(f"[视频/摄像头] 结果已保存到 {out_dir / 'video'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FileNotFoundError as exc:
        print(f"[错误] {exc}")
        print("提示：先运行 python Code/train.py 训练出 Model/best.pt，"
              "或用 --weights 指定已有的权重文件。")
        sys.exit(1)
