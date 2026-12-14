"""COCO 桌面物品数据集制备脚本（纯标准库实现，不依赖第三方包）

从 COCO 2017 中筛选出「桌面常见物品」类别，转换为 YOLO 格式，并按比例划分
train / val / test 三个子集，输出到 Dataset/ 目录。

目录结构（脚本自动生成）：
    Dataset/
    ├── images/
    │   ├── train/  val/  test/
    ├── labels/
    │   ├── train/  val/  test/
    ├── data.yaml          # 给 Ultralytics 用的数据集配置
    └── stats.json         # 各子集 / 各类别数量统计

用法：
    python Code/prepare_dataset.py                 # 默认：val2017(约 815MB) + 标注(约 253MB)
    python Code/prepare_dataset.py --keep-zip      # 保留下载的 zip 以支持断点续传
    python Code/prepare_dataset.py --classes cup,bottle,book,laptop,mouse,keyboard,cell phone,book
    python Code/prepare_dataset.py --ratio 0.7 0.15 0.15 --seed 2025

说明：
    为了控制下载体积（COCO train2017 原包 18GB），默认只用 COCO val2017 的
    5000 张图做「小样本实验」。如果之后想加 train2017，把 --zips 换成
    train2017 并相应改 --ann 即可（见 --help）。
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

# ----------------------------------------------------------------------------
# 默认配置
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]          # 项目根目录
DATASET_DIR = ROOT / "Dataset"                      # 输出目录
DOWNLOAD_DIR = DATASET_DIR / "_download"            # 下载缓存目录

VAL2017_URL = "http://images.cocodataset.org/zips/val2017.zip"
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

# 从 COCO 80 类中挑出的「桌面常见物品」20 类（顺序即 YOLO 的类别 id）
DEFAULT_CLASSES = [
    "cup", "bottle", "wine glass", "bowl", "fork",
    "knife", "spoon", "laptop", "mouse", "keyboard",
    "cell phone", "book", "clock", "scissors", "vase",
    "potted plant", "remote", "tv", "toothbrush", "hair drier",
]


# ----------------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------------
def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


# 下载器：默认强制「不走系统代理」（国内代理转发 images.cocodataset.org 往往极慢），
# 需要代理时用 --proxy http://127.0.0.1:7890 显式指定。
_OPENER: urllib.request.OpenerDirector | None = None


def set_proxy(proxy: str | None) -> None:
    """设置下载是否走代理。proxy=None 表示强制直连。"""
    global _OPENER
    handlers = [urllib.request.ProxyHandler(
        {"http": proxy, "https": proxy} if proxy else {})]
    _OPENER = urllib.request.build_opener(*handlers)
    print(f"[网络] {'代理 ' + proxy if proxy else '直连（不使用系统代理）'}")


def _opener() -> urllib.request.OpenerDirector:
    global _OPENER
    if _OPENER is None:
        set_proxy(None)
    return _OPENER


def download(url: str, dst: Path, retries: int = 5) -> Path:
    """带断点续传的下载。dst 已存在且大小正确时直接跳过。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    opener = _opener()
    for attempt in range(1, retries + 1):
        try:
            # 先探测远端大小
            req = urllib.request.Request(url, method="HEAD")
            with opener.open(req, timeout=30) as resp:
                total = int(resp.headers.get("Content-Length", 0))
            if dst.exists() and total and dst.stat().st_size == total:
                print(f"[跳过] 已存在完整文件：{dst.name} ({human_size(total)})")
                return dst

            pos = dst.stat().st_size if dst.exists() else 0
            if pos and total and pos < total:
                print(f"[续传] {dst.name} 从 {human_size(pos)} / {human_size(total)} 继续")
            else:
                pos = 0
                print(f"[下载] {dst.name} ({human_size(total)}) -> {dst}")

            headers = {"Range": f"bytes={pos}-"} if pos else {}
            req = urllib.request.Request(url, headers=headers)
            t0 = time.time()
            with opener.open(req, timeout=60) as resp, open(dst, "ab") as f:
                done = pos
                last_print = 0.0
                while True:
                    chunk = resp.read(4 * 1024 * 1024)   # 4MB
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if now - last_print > 3:
                        speed = (done - pos) / max(now - t0, 1e-6)
                        pct = done / total * 100 if total else 0
                        print(f"      {pct:5.1f}%  {human_size(done)}  {human_size(speed)}/s", flush=True)
                        last_print = now
            print(f"[完成] {dst.name}  {human_size(dst.stat().st_size)}  用时 {time.time() - t0:.1f}s")
            return dst
        except Exception as exc:  # noqa: BLE001
            print(f"[警告] 第 {attempt} 次下载失败：{exc}")
            if attempt == retries:
                raise
            time.sleep(3)
    raise RuntimeError("下载失败")


def load_coco(ann_json: Path) -> tuple[dict, dict]:
    """返回 (images_by_id, annotations_by_image_id)。"""
    print(f"[解析] 标注文件 {ann_json.name} ...", flush=True)
    with open(ann_json, "r", encoding="utf-8") as f:
        coco = json.load(f)

    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    images = {im["id"]: im for im in coco["images"]}
    anns = defaultdict(list)
    for a in coco["annotations"]:
        name = cat_name.get(a["category_id"])
        if name is not None:
            anns[a["image_id"]].append((name, a["bbox"], a.get("iscrowd", 0)))
    print(f"[解析] {len(images)} 张图 / {len(coco['annotations'])} 个标注")
    return images, anns


def build_splits(
    images: dict,
    anns: dict,
    classes: list[str],
    ratio: tuple[float, float, float],
    seed: int,
    max_images: int | None,
) -> dict[str, list[int]]:
    """只保留包含目标类别的图，再按比例打乱切分。"""
    wanted = set(classes)
    keep = [iid for iid, items in anns.items() if any(n in wanted for n, _, _ in items)]
    print(f"[筛选] 含目标类别的图片：{len(keep)} / {len(images)}")

    if max_images and len(keep) > max_images:
        random.Random(seed).shuffle(keep)
        keep = keep[:max_images]
        print(f"[裁剪] 按 --max-images 保留 {len(keep)} 张")

    random.Random(seed).shuffle(keep)
    n = len(keep)
    n_train = int(n * ratio[0])
    n_val = int(n * ratio[1])
    splits = {
        "train": keep[:n_train],
        "val": keep[n_train:n_train + n_val],
        "test": keep[n_train + n_val:],
    }
    for k, v in splits.items():
        pct = len(v) / max(n, 1) * 100
        print(f"[划分] {k:5s} {len(v):5d} 张 ({pct:.1f}%)")
    return splits


def write_split(
    split: str,
    image_ids: list[int],
    images: dict,
    anns: dict,
    classes: list[str],
    extracted_img_dir: Path,
    out_dir: Path,
) -> dict[str, int]:
    """把图片移动到 images/<split>/，并写 YOLO 格式标签到 labels/<split>/。"""
    cls_index = {name: i for i, name in enumerate(classes)}
    img_out = out_dir / "images" / split
    lbl_out = out_dir / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    per_class = defaultdict(int)
    missing = 0
    written = 0
    for iid in image_ids:
        info = images[iid]
        src = extracted_img_dir / info["file_name"]
        if not src.exists():
            missing += 1
            continue

        w, h = info["width"], info["height"]
        lines = []
        for name, bbox, iscrowd in anns[iid]:
            if name not in cls_index or iscrowd:
                continue
            x, y, bw, bh = bbox
            if bw <= 1 or bh <= 1:          # 过滤极小目标
                continue
            cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
            lines.append(f"{cls_index[name]} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}\n")
            per_class[name] += 1
        if not lines:
            continue

        shutil.move(str(src), str(img_out / info["file_name"]))
        # 关键：标签文件名必须与图片文件名（去掉后缀）完全一致，
        # 否则 Ultralytics 按 stem 找不到标签，会把所有图当成无标注背景图。
        (lbl_out / f"{Path(info['file_name']).stem}.txt").write_text("".join(lines), encoding="utf-8")
        written += 1

    print(f"[写出] {split:5s} 图片 {written} 张，标签 {written} 个，缺失源图 {missing} 张")
    return dict(per_class)


def write_data_yaml(out_dir: Path, classes: list[str]) -> Path:
    yaml_path = out_dir / "data.yaml"
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(classes))
    yaml_path.write_text(
        "# 由 Code/prepare_dataset.py 自动生成（COCO 桌面物品子集）\n"
        f"path: {out_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "\n"
        f"nc: {len(classes)}\n"
        "names:\n"
        f"{names}\n",
        encoding="utf-8",
    )
    print(f"[生成] {yaml_path}")
    return yaml_path


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="制备 COCO 桌面物品 YOLO 数据集")
    parser.add_argument("--ratio", nargs=3, type=float, default=[0.8, 0.1, 0.1],
                        metavar=("TRAIN", "VAL", "TEST"), help="划分比例，默认 0.8 0.1 0.1")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    parser.add_argument("--classes", type=str, default=",".join(DEFAULT_CLASSES),
                        help="逗号分隔的类别名（必须是 COCO 80 类里的名字）")
    parser.add_argument("--max-images", type=int, default=None, help="最多使用多少张图（调试用）")
    parser.add_argument("--keep-zip", action="store_true", help="保留下载的 zip 文件")
    parser.add_argument("--proxy", type=str, default="", metavar="URL",
                        help="下载走指定代理，如 http://127.0.0.1:7890；留空则强制直连（推荐）")
    parser.add_argument("--out", type=str, default=str(DATASET_DIR), help="输出目录，默认 Dataset/")
    args = parser.parse_args()

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    if len(set(classes)) != len(classes):
        print("[错误] 类别名重复，请检查 --classes")
        return 1
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    set_proxy(args.proxy.strip() or None)
    print(f"[配置] 类别数 {len(classes)}：{', '.join(classes)}")
    print(f"[配置] 输出目录 {out_dir}")

    # 1) 下载
    img_zip = download(VAL2017_URL, DOWNLOAD_DIR / "val2017.zip")
    ann_zip = download(ANN_URL, DOWNLOAD_DIR / "annotations_trainval2017.zip")

    # 2) 解压（只解需要的成员）
    extracted = out_dir / "_extracted"
    img_dir = extracted / "val2017"
    ann_json = extracted / "annotations" / "instances_val2017.json"
    if not img_dir.exists() or not ann_json.exists():
        print("[解压] 正在解压 val2017 图片与 val2017 标注 ...", flush=True)
        extracted.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(img_zip) as zf:
            zf.extractall(extracted)
        with zipfile.ZipFile(ann_zip) as zf:
            for member in zf.namelist():
                if member.endswith("instances_val2017.json"):
                    zf.extract(member, extracted)
        print("[解压] 完成")
    else:
        print("[跳过] 已解压过，直接复用")

    # 3) 解析 + 划分
    images, anns = load_coco(ann_json)
    splits = build_splits(images, anns, classes, tuple(args.ratio), args.seed, args.max_images)

    # 4) 写出（先清空旧的 images/labels，避免残留）
    for sub in ("images", "labels"):
        target = out_dir / sub
        if target.exists():
            shutil.rmtree(target)
    per_class = {}
    for split, ids in splits.items():
        per_class[split] = write_split(split, ids, images, anns, classes, img_dir, out_dir)

    # 5) 统计 + 配置
    stats = {
        "source": "COCO val2017",
        "classes": classes,
        "num_classes": len(classes),
        "ratio": args.ratio,
        "seed": args.seed,
        "images": {k: len(v) for k, v in splits.items()},
        "instances_per_class": per_class,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    write_data_yaml(out_dir, classes)

    # 6) 清理
    shutil.rmtree(extracted, ignore_errors=True)
    if not args.keep_zip:
        shutil.rmtree(DOWNLOAD_DIR, ignore_errors=True)
        print("[清理] 已删除下载缓存（--keep-zip 可保留）")

    total = sum(len(v) for v in splits.values())
    print("\n" + "=" * 56)
    print(f"数据集就绪：{out_dir}")
    print(f"  总计 {total} 张图，train/val/test = "
          f"{len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])}")
    print(f"  配置文件：{out_dir / 'data.yaml'}")
    print("=" * 56)
    return 0


if __name__ == "__main__":
    sys.exit(main())
