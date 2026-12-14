"""train.py —— 训练 YOLOv8，逐轮记录耗时 / 损失 / 准确率，画曲线，权重存 Model/

用法：
    python Code/train.py                        # 默认 15 轮，yolov8n，imgsz=640
    python Code/train.py --arch yolov8s.pt --batch 8 --epochs 15
    python Code/train.py --device cpu           # 没有显卡时
    python Code/train.py --resume               # 断点续训（从上次 last.pt 继续）

记录的指标（Results/train_log.csv，每轮追加一行，训练中断也不丢数据）：
    epoch            轮次
    time_sec         本轮训练+验证耗时（秒）
    train_total/box/cls/dfl_loss   训练集平均损失
    val_box/cls/dfl_loss           验证集损失
    val_precision / val_recall     验证集精确率 / 召回率
    val_map50 / val_map50_95       验证集 mAP50 / mAP50-95（mAP50 即「准确率」）

说明：目标检测任务没有分类任务那种「准确率」，业界统一用 mAP50 / mAP50-95 衡量，
      所以本脚本用 mAP50 作为「准确率」写入日志和曲线；训练集只统计损失。
      训练结束后会额外在【测试集 test】上做一次独立评估（不参与调参，避免数据泄漏）。
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 让 `python Code/train.py` 和 `python -m Code.train` 都能 import 同目录的 model.py
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M  # noqa: E402

CSV_FIELDS = [
    "epoch",
    "time_sec",
    "train_total_loss",
    "train_box_loss",
    "train_cls_loss",
    "train_dfl_loss",
    "val_box_loss",
    "val_cls_loss",
    "val_dfl_loss",
    "val_precision",
    "val_recall",
    "val_map50",
    "val_map50_95",
]


# ===========================================================================
# 逐轮日志器（挂在 Ultralytics 的回调上，不依赖其内部实现细节）
# ===========================================================================
class EpochLogger:
    """收集「每轮」的耗时、训练损失、验证指标，并实时写 CSV。

    兼容不同 Ultralytics 版本：8.4 起 trainer.loss_items 是 dict
    （`{"box_loss": tensor, ...}`），更早的版本是 tensor([box, cls, dfl])。
    """

    def __init__(self, csv_path: Path, total_epochs: int | None = None):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []
        self.total_epochs = total_epochs
        self._t0: float | None = None
        self._loss_acc: dict[str, float] = {}
        self._loss_n = 0
        # 每次训练重新写表头（同一次训练中途失败重跑时，Results/train_* 目录里还有
        # Ultralytics 自己的 results.csv 可查）
        with open(self.csv_path, "w", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    # ---- 回调 1：一轮开始，重置计时与损失累计 ----
    def on_train_epoch_start(self, trainer):
        self._t0 = time.time()
        self._loss_acc = {}
        self._loss_n = 0

    @staticmethod
    def _to_float(value) -> float:
        try:
            if hasattr(value, "detach"):
                return float(value.detach().float().cpu())
            return float(value)
        except Exception:  # noqa: BLE001
            return float("nan")

    # ---- 回调 2：每个 batch 累加训练损失 ----
    def on_train_batch_end(self, trainer):
        items = getattr(trainer, "loss_items", None)
        if not items:
            return
        if isinstance(items, dict):                     # Ultralytics >= 8.4
            pairs = list(items.items())
        else:                                           # 旧版本：tensor([box, cls, dfl])
            names = tuple(getattr(trainer, "loss_names", ()) or ()) or ("box_loss", "cls_loss", "dfl_loss")
            values = items.tolist() if hasattr(items, "tolist") else [items]
            pairs = list(zip(names, values))
        for name, value in pairs:
            self._loss_acc[name] = self._loss_acc.get(name, 0.0) + self._to_float(value)
        self._loss_n += 1

    def _mean(self, keyword: str) -> float:
        """按名称关键字（box/cls/dfl）取该轮平均损失。"""
        for name, total in self._loss_acc.items():
            if keyword in name.lower():
                return total / max(self._loss_n, 1)
        return float("nan")

    # ---- 回调 3：一轮训练+验证结束，汇总指标并写盘 ----
    def on_fit_epoch_end(self, trainer):
        epoch_no = int(getattr(trainer, "epoch", 0)) + 1
        # 训练结束后 Ultralytics 还会额外触发一次 on_fit_epoch_end 记录 best 指标，过滤掉
        if self.total_epochs and epoch_no > self.total_epochs:
            return
        if any(r["epoch"] == epoch_no for r in self.rows):
            return

        elapsed = time.time() - (self._t0 or time.time())

        # 训练损失（整个 epoch 的 batch 平均）
        t_box, t_cls, t_dfl = self._mean("box"), self._mean("cls"), self._mean("dfl")
        t_total = t_box + t_cls + t_dfl

        # 验证指标（Ultralytics 在 on_fit_epoch_end 时已填好 trainer.metrics）
        m = trainer.metrics or {}

        def get(key, default=float("nan")):
            return float(m.get(key, default))

        row = {
            "epoch": epoch_no,
            "time_sec": round(elapsed, 1),
            "train_total_loss": round(t_total, 4),
            "train_box_loss": round(t_box, 4),
            "train_cls_loss": round(t_cls, 4),
            "train_dfl_loss": round(t_dfl, 4),
            "val_box_loss": round(get("val/box_loss"), 4),
            "val_cls_loss": round(get("val/cls_loss"), 4),
            "val_dfl_loss": round(get("val/dfl_loss"), 4),
            "val_precision": round(get("metrics/precision(B)"), 5),
            "val_recall": round(get("metrics/recall(B)"), 5),
            "val_map50": round(get("metrics/mAP50(B)"), 5),
            "val_map50_95": round(get("metrics/mAP50-95(B)"), 5),
        }
        self.rows.append(row)
        with open(self.csv_path, "a", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)

        print(
            f"[Epoch {row['epoch']:2d}] {row['time_sec']:6.1f}s | "
            f"train_loss {row['train_total_loss']:.3f} "
            f"(box {row['train_box_loss']:.3f} cls {row['train_cls_loss']:.3f} dfl {row['train_dfl_loss']:.3f}) | "
            f"val_loss {row['val_box_loss'] + row['val_cls_loss'] + row['val_dfl_loss']:.3f} | "
            f"P {row['val_precision']:.3f} R {row['val_recall']:.3f} "
            f"mAP50 {row['val_map50']:.3f} mAP50-95 {row['val_map50_95']:.3f}",
            flush=True,
        )


# ===========================================================================
# 曲线绘制
# ===========================================================================
def plot_curves(rows: list[dict], out_dir: Path) -> list[Path]:
    """绘制损失曲线、准确率(mAP)曲线、每轮耗时图，返回生成的文件列表。"""
    if not rows:
        return []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[警告] 未安装 matplotlib，跳过曲线绘制（pip install matplotlib）")
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = [r["epoch"] for r in rows]
    saved: list[Path] = []

    def series(key):
        return [r[key] for r in rows]

    # ---- 1) 损失曲线 ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].plot(epochs, series("train_total_loss"), "o-", label="total", linewidth=2)
    axes[0].plot(epochs, series("train_box_loss"), "s--", label="box", alpha=0.8)
    axes[0].plot(epochs, series("train_cls_loss"), "^--", label="cls", alpha=0.8)
    axes[0].plot(epochs, series("train_dfl_loss"), "v--", label="dfl", alpha=0.8)
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, series("val_box_loss"), "o-", label="box")
    axes[1].plot(epochs, series("val_cls_loss"), "s-", label="cls")
    axes[1].plot(epochs, series("val_dfl_loss"), "^-", label="dfl")
    axes[1].set_title("Validation Loss")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle("YOLOv8 Loss Curves", fontsize=13)
    fig.tight_layout()
    p = out_dir / "loss_curves.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # ---- 2) 准确率曲线（mAP 即检测任务的准确率） ----
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(epochs, series("val_map50"), "o-", label="mAP50 (accuracy)", linewidth=2.2)
    ax.plot(epochs, series("val_map50_95"), "s-", label="mAP50-95", linewidth=2.0)
    ax.plot(epochs, series("val_precision"), "--", label="precision", alpha=0.7)
    ax.plot(epochs, series("val_recall"), "--", label="recall", alpha=0.7)
    ax.set_title("Validation Accuracy Curves (mAP)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p = out_dir / "accuracy_curves.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # ---- 3) 每轮耗时 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.bar(epochs, series("time_sec"), color="#4c72b0", alpha=0.85)
    avg = sum(series("time_sec")) / len(rows)
    ax.axhline(avg, color="#c44e52", linestyle="--", label=f"avg {avg:.1f}s")
    ax.set_title("Time per Epoch")
    ax.set_xlabel("epoch")
    ax.set_ylabel("seconds")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p = out_dir / "epoch_time.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)
    return saved


# ===========================================================================
# 训练后在测试集上做一次独立评估
# ===========================================================================
def evaluate_on_test(weights: Path, imgsz: int, batch: int, device, out_dir: Path) -> dict | None:
    """用 best.pt 在 Dataset 的 test 划分上评估，结果写 Results/test_metrics.json。"""
    if not (M.DATASET_DIR / "images" / "test").is_dir():
        print("[跳过] 没有 test 划分，略过测试集评估")
        return None
    try:
        ym = M.load_trained_model(weights)
        metrics = ym.val(
            data=str(M.DATA_YAML),
            split="test",
            imgsz=imgsz,
            batch=batch,
            device=device,
            project=str(out_dir),
            name="test_eval",
            exist_ok=True,
            plots=True,
            verbose=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[警告] 测试集评估失败：{exc}")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    box = metrics.box
    result = {
        "weights": str(weights),
        "split": "test",
        "num_images": M.dataset_summary().get("test"),
        "results_dict": {k: float(v) for k, v in metrics.results_dict.items()},
        "speed_ms": {k: float(v) for k, v in getattr(metrics, "speed", {}).items()},
        "per_class": [],
    }
    try:
        names = metrics.names
        for i, ap in enumerate(box.maps):
            cls_id = int(box.ap_class_index[i])
            if isinstance(names, dict):
                cls_name = names.get(cls_id, str(cls_id))
            else:
                cls_name = names[cls_id] if cls_id < len(names) else str(cls_id)
            result["per_class"].append({
                "class_id": cls_id,
                "class_name": cls_name,
                "mAP50-95": float(ap),
                "mAP50": float(box.ap50[i]),
                "precision": float(box.p[i]),
                "recall": float(box.r[i]),
            })
    except Exception as exc:  # noqa: BLE001
        print(f"[警告] 逐类指标读取失败（不影响总体指标）：{exc}")

    # 逐类指标另外存一份 CSV，方便写报告
    per_class_csv = out_dir / "test_per_class.csv"
    with open(per_class_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["class_id", "class_name", "mAP50-95", "mAP50", "precision", "recall"])
        writer.writeheader()
        writer.writerows(result["per_class"])

    json_path = out_dir / "test_metrics.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    rd = result["results_dict"]
    print("\n" + "=" * 60)
    print("测试集(test)评估结果")
    for key in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
        if key in rd:
            print(f"  {key:24s}: {rd[key]:.4f}")
    print(f"  逐类指标: {per_class_csv}")
    print(f"  总体指标: {json_path}")
    print("=" * 60)
    return result


# ===========================================================================
# 主流程
# ===========================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练 YOLOv8 桌面物品检测模型")
    p.add_argument("--arch", type=str, default=M.DEFAULT_ARCH,
                   help="预训练权重，默认 yolov8n.pt（可选 yolov8s.pt / yolov8m.pt）")
    p.add_argument("--epochs", type=int, default=15, help="训练轮数，默认 15")
    p.add_argument("--imgsz", type=int, default=640, help="输入尺寸，默认 640")
    p.add_argument("--batch", type=int, default=16, help="batch size，8G 显卡建议 8~16")
    p.add_argument("--device", type=str, default="", help="设备，如 0 / 0,1 / cpu；留空自动选择")
    p.add_argument("--workers", type=int, default=4, help="DataLoader 线程，Windows 报错就调成 0")
    p.add_argument("--patience", type=int, default=0, help="早停耐心值，0 表示不早停")
    p.add_argument("--seed", type=int, default=0, help="随机种子")
    p.add_argument("--resume", action="store_true", help="从 Model/last.pt 断点续训")
    p.add_argument("--no-test", action="store_true", help="训练完不跑测试集评估")
    p.add_argument("--data", type=str, default=str(M.DATA_YAML), help="数据集 yaml 路径")
    p.add_argument("--name", type=str, default="", help="本次训练的名字（用于 Results/ 子目录）")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = args.device.strip() or None
    run_name = args.name or f"train_{Path(args.arch).stem}"

    # ---- 0) 前置检查 ----
    if not M.dataset_ready(args.data):
        print(f"[错误] 数据集未就绪：{args.data}")
        print("请先运行：python Code/prepare_dataset.py")
        return 1
    M.ensure_dirs()
    summary = M.dataset_summary()
    print("=" * 60)
    print(f"数据集     : {args.data}")
    print(f"子集数量   : train={summary['train']}  val={summary['val']}  test={summary['test']}")
    print(f"类别数     : {M.NUM_CLASSES}")
    print(f"模型 / 轮数: {args.arch}  /  {args.epochs} epochs  imgsz={args.imgsz} batch={args.batch}")
    print("=" * 60)

    # ---- 1) 建模型 + 挂回调 ----
    # 断点续训必须从 last.pt 恢复，不能再用预训练骨干
    if args.resume and (M.MODEL_DIR / "last.pt").exists():
        print(f"[续训] 从 {M.MODEL_DIR / 'last.pt'} 恢复")
        yolo = M.build_model(M.MODEL_DIR / "last.pt")
    else:
        yolo = M.build_model(args.arch)
    logger = EpochLogger(M.RESULTS_DIR / "train_log.csv", total_epochs=args.epochs)
    yolo.add_callback("on_train_epoch_start", logger.on_train_epoch_start)
    yolo.add_callback("on_train_batch_end", logger.on_train_batch_end)
    yolo.add_callback("on_fit_epoch_end", logger.on_fit_epoch_end)

    # ---- 2) 训练 ----
    t_start = time.time()
    results = yolo.train(
        data=str(Path(args.data)),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        project=str(M.RESULTS_DIR),
        name=run_name,
        exist_ok=True,
        resume=args.resume,
        plots=True,
        verbose=True,
    )
    total_time = time.time() - t_start
    save_dir = Path(getattr(yolo.trainer, "save_dir", M.RESULTS_DIR / run_name))

    # ---- 3) 权重入库到 Model/ ----
    for src_name, dst_name in (("best.pt", "best.pt"), ("last.pt", "last.pt")):
        src = save_dir / "weights" / src_name
        if src.exists():
            shutil.copy2(src, M.MODEL_DIR / dst_name)
            print(f"[权重] {src} -> {M.MODEL_DIR / dst_name}")
    best_path = M.MODEL_DIR / "best.pt"

    # ---- 4) 画曲线 ----
    curve_files = plot_curves(logger.rows, M.RESULTS_DIR / "curves")
    for p in curve_files:
        print(f"[曲线] {p}")

    # ---- 5) 训练结束汇总 ----
    summary_json = {
        "arch": args.arch,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": str(device) if device else "auto",
        "seed": args.seed,
        "train_time_sec": round(total_time, 1),
        "train_time_min": round(total_time / 60, 1),
        "avg_epoch_sec": round(total_time / max(len(logger.rows), 1), 1),
        "best_val_map50": max((r["val_map50"] for r in logger.rows), default=None),
        "best_val_map50_95": max((r["val_map50_95"] for r in logger.rows), default=None),
        "weights": str(best_path),
        "log_csv": str(M.RESULTS_DIR / "train_log.csv"),
    }
    (M.RESULTS_DIR / "train_summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")

    if logger.rows:
        best = max(logger.rows, key=lambda r: r["val_map50"])
        print("\n" + "=" * 60)
        print(f"训练完成：{len(logger.rows)} 轮，总耗时 {total_time / 60:.1f} 分钟，"
              f"平均每轮 {total_time / len(logger.rows):.1f}s")
        print(f"最佳验证 mAP50    : {best['val_map50']:.4f}（第 {best['epoch']} 轮）")
        print(f"最佳验证 mAP50-95 : {best['val_map50_95']:.4f}")
        print(f"日志 : {M.RESULTS_DIR / 'train_log.csv'}")
        print(f"权重 : {best_path}")
        print("=" * 60)

    # ---- 6) 测试集独立评估 ----
    if not args.no_test and best_path.exists():
        evaluate_on_test(best_path, args.imgsz, args.batch, device, M.RESULTS_DIR)

    print(f"\n下一步：python Code/test.py --source <你的图片路径>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
