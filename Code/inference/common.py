"""类别表、JSON 解析、类别对齐、GT 读取（与二阶段 compare.py 同一套口径）。"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

DEFAULT_CLASSES = [
    "cup", "bottle", "wine glass", "bowl", "fork",
    "knife", "spoon", "laptop", "mouse", "keyboard",
    "cell phone", "book", "clock", "scissors", "vase",
    "potted plant", "remote", "tv", "toothbrush", "hair drier",
]


def load_class_names(yaml_path: Path | str) -> list[str]:
    """从 data.yaml 的 names 段读类别表；读不到时回退默认 20 类。"""
    yaml_path = Path(yaml_path)
    if yaml_path.exists():
        text = yaml_path.read_text(encoding="utf-8")
        block = re.search(r"^names:\s*\n(.*)", text, re.M | re.S)
        if block:
            pairs = re.findall(r"^\s*(\d+)\s*:\s*(.+?)\s*$", block.group(1), re.M)
            if pairs:
                items = sorted((int(i), n.strip().strip("\"'")) for i, n in pairs)
                return [name for _, name in items]
    return list(DEFAULT_CLASSES)


def parse_json_block(raw: str) -> dict | None:
    """从模型输出里抠出第一个 JSON 对象（容忍 ```json 围栏与前后解释文字）。"""
    if not raw:
        return None
    text = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:i + 1]
                try:
                    return json.loads(candidate)
                except Exception:  # noqa: BLE001
                    try:
                        return json.loads(re.sub(r",\s*}", "}", candidate))
                    except Exception:  # noqa: BLE001
                        return None
    return None


def canon_class(name: str, class_names: list[str]) -> str | None:
    """把模型输出的自由类别名对齐到类别表（大小写/单复数/包含关系）。"""
    n = str(name).strip().lower().replace("_", " ").replace("-", " ")
    if n in class_names:
        return n
    for c in class_names:
        if n == c or n == c + "s" or n.rstrip("s") == c or c in n or n in c:
            return c
    return None


def vlm_to_counts(parsed: dict | None, class_names: list[str]) -> tuple[dict[str, int], int]:
    """把 VLM 的 JSON 转成 {类名: 数量}，返回 (计数, 无法归类条目数)。"""
    counts: dict[str, int] = {}
    if not parsed:
        return counts, 0
    items = parsed.get("items")
    dropped = 0
    if isinstance(items, list):
        for it in items:
            if not isinstance(it, dict):
                continue
            name = str(it.get("name", "")).strip().lower()
            try:
                num = int(round(float(it.get("count", it.get("quantity", 1)))))
            except Exception:  # noqa: BLE001
                continue
            canon = canon_class(name, class_names)
            if canon is None:
                dropped += 1
                continue
            counts[canon] = counts.get(canon, 0) + max(num, 0)
    else:
        for k, v in parsed.items():
            if isinstance(v, (int, float)):
                canon = canon_class(str(k), class_names)
                if canon:
                    counts[canon] = counts.get(canon, 0) + int(v)
                else:
                    dropped += 1
    return counts, dropped


def gt_counts(label_path: Path | str, class_names: list[str]) -> dict[str, int]:
    """从 YOLO 标注文件读人工标注计数；文件不存在返回 {}。"""
    label_path = Path(label_path)
    if not label_path.exists():
        return {}
    counts: Counter = Counter()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        if 0 <= idx < len(class_names):
            counts[class_names[idx]] += 1
    return dict(counts)


def find_gt_label(stem: str, dataset_dir: Path) -> Path | None:
    """按文件名 stem 在 Dataset/labels/{val,test,train} 里找标注。"""
    for split in ("val", "test", "train"):
        p = Path(dataset_dir) / "labels" / split / f"{stem}.txt"
        if p.exists():
            return p
    return None


def side_by_side_metrics(gt: dict[str, int], yolo: dict[str, int], vlm: dict[str, int]) -> dict:
    """单图指标：各自总数误差、逐类是否完全一致。"""
    return {
        "gt_total": sum(gt.values()) if gt else 0,
        "yolo_total": sum(yolo.values()),
        "vlm_total": sum(vlm.values()),
        "yolo_abs_err": abs(sum(yolo.values()) - sum(gt.values())) if gt else None,
        "vlm_abs_err": abs(sum(vlm.values()) - sum(gt.values())) if gt else None,
        "yolo_exact": (yolo == gt) if gt else None,
        "vlm_exact": (vlm == gt) if gt else None,
        "same_counts": yolo == vlm,
    }
