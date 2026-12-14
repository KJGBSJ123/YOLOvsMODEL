"""model.py —— 模型定义与项目路径/类别管理

职责：只负责「模型怎么来的」和「项目里的路径、类别表」，
不包含训练循环，也不包含推理脚本（那两块分别在 train.py / test.py）。

三个文件的协作关系：
    model.py   -> 构建 / 加载 YOLOv8 模型，读取 Dataset/data.yaml 里的类别表
    train.py   -> 调 model.py 建模型，训练 15 轮，记录日志与曲线，权重存 Model/
    test.py    -> 调 model.py 加载 Model/best.pt，传图片路径，返回一张画好框的图片
"""

from __future__ import annotations

import re
from pathlib import Path

# ============================================================================
# 一、项目路径（全部基于本文件的上一级目录，随便在哪运行脚本都能定位正确）
# ============================================================================
ROOT = Path(__file__).resolve().parents[1]      # 项目根目录 YOLOvsMODEL/
DATASET_DIR = ROOT / "Dataset"                  # 数据集（由 prepare_dataset.py 生成）
DATA_YAML = DATASET_DIR / "data.yaml"           # Ultralytics 数据集配置
MODEL_DIR = ROOT / "Model"                      # 训练出来的权重（best.pt / last.pt）
RESULTS_DIR = ROOT / "Results"                  # 训练日志、曲线、推理结果

# ============================================================================
# 二、类别表（与 Dataset/data.yaml 保持一致；优先从 yaml 动态读取）
# ============================================================================
# COCO 桌面 20 类子集：顺序 = prepare_dataset.py 写进标签的类别 id
DEFAULT_CLASS_NAMES = [
    "cup", "bottle", "wine glass", "bowl", "fork",
    "knife", "spoon", "laptop", "mouse", "keyboard",
    "cell phone", "book", "clock", "scissors", "vase",
    "potted plant", "remote", "tv", "toothbrush", "hair drier",
]

# 训练用的默认骨干：yolov8n 最快，8G 显存舒服；想涨点可改 yolov8s.pt / yolov8m.pt
DEFAULT_ARCH = "yolov8n.pt"


def load_class_names(yaml_path: Path | str = DATA_YAML) -> list[str]:
    """从 data.yaml 的 names 段读取类别表；读不到时回退到内置默认值。

    只做极简解析，避免引入 pyyaml 依赖（prepare_dataset.py 也能独立运行）。
    """
    yaml_path = Path(yaml_path)
    if yaml_path.exists():
        text = yaml_path.read_text(encoding="utf-8")
        block = re.search(r"^names:\s*\n(.*)", text, re.M | re.S)
        if block:
            pairs = re.findall(r"^\s*(\d+)\s*:\s*(.+?)\s*$", block.group(1), re.M)
            if pairs:
                items = sorted((int(i), n.strip().strip("\"'")) for i, n in pairs)
                return [name for _, name in items]
    return list(DEFAULT_CLASS_NAMES)


CLASS_NAMES = load_class_names()
NUM_CLASSES = len(CLASS_NAMES)


# ============================================================================
# 三、目录准备与数据集自检
# ============================================================================
def ensure_dirs() -> None:
    """确保 Model/ 和 Results/ 存在。"""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def dataset_ready(data_yaml: Path | str = DATA_YAML) -> bool:
    """检查数据集是否已经制备好（data.yaml + train/val 图片目录）。"""
    data_yaml = Path(data_yaml)
    if not data_yaml.exists():
        return False
    for sub in ("images/train", "images/val"):
        if not (DATASET_DIR / sub).is_dir():
            return False
    return True


def dataset_summary() -> dict[str, int]:
    """返回各子集图片数量，供训练前打印。"""
    summary = {}
    for split in ("train", "val", "test"):
        d = DATASET_DIR / "images" / split
        summary[split] = len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png"))) if d.is_dir() else 0
    return summary


# ============================================================================
# 四、模型构建 / 加载
# ============================================================================
def build_model(arch: str | Path = DEFAULT_ARCH):
    """构建一个 YOLOv8 检测模型。

    Args:
        arch: 预训练权重名（如 "yolov8n.pt"，优先用 Model/ 下的本地文件，
              没有则自动下载）或本地 .pt / .yaml 路径。用 .yaml 则是随机初始化、从头训练。

    Returns:
        ultralytics.YOLO 实例
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "未安装 ultralytics。请先激活 conda 环境并执行：\n"
            "    pip install ultralytics\n"
            "并用 cu128 索引安装 PyTorch（RTX 50 系必须）：\n"
            "    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
        ) from exc

    # 预训练骨干统一放 Model/ 目录：传 "yolov8n.pt" 时自动找 Model/yolov8n.pt
    arch_path = Path(arch)
    if not arch_path.exists() and not arch_path.is_absolute():
        candidate = MODEL_DIR / arch_path.name
        if candidate.exists():
            arch_path = candidate
    return YOLO(str(arch_path if arch_path.exists() else arch))


def load_trained_model(weights: str | Path | None = None):
    """加载训练好的权重（默认 Model/best.pt）。"""
    weights = Path(weights) if weights else MODEL_DIR / "best.pt"
    if not weights.exists():
        raise FileNotFoundError(
            f"找不到权重文件：{weights}\n"
            "请先运行 python Code/train.py 训练模型，"
            "或用 --weights 指定已有的 .pt 文件。"
        )
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("未安装 ultralytics，请先激活 conda 环境：pip install ultralytics") from exc

    return YOLO(str(weights))


# ============================================================================
# 五、自测：python Code/model.py
# ============================================================================
if __name__ == "__main__":
    print(f"项目根目录 : {ROOT}")
    print(f"数据集配置 : {DATA_YAML}  (存在: {DATA_YAML.exists()})")
    print(f"类别数     : {NUM_CLASSES}")
    print(f"类别表     : {', '.join(CLASS_NAMES)}")
    print(f"数据集就绪 : {dataset_ready()}")
    if dataset_ready():
        print(f"子集数量   : {dataset_summary()}")
