"""compare.py —— 方案二：视觉大模型 vs 方案一：YOLO 的逐图对比

考核要求「同一组输入、两种方案、并排展示与对比」，本脚本把这条链路打通：

    同一张图片
      ├─ 方案一（YOLO）：Code/model.py 加载 Model/best.pt → 检测框 → 按类计数
      ├─ 方案二（VLM）：Qwen3-VL-2B-Instruct 本地推理 → 按提示词输出 JSON 物品清单 → 按类计数
      └─ 对比：各自与人工标注(GT)比 + 两者互相比较，统计数量误差/精确率/召回率/耗时

输出全部落在 Compare/ 目录：
    Compare/per_image/<图名>.json         单图完整记录（GT / YOLO / VLM 三方计数 + VLM 原始输出）
    Compare/per_image/<图名>.jpg          左右并排对比图（左：YOLO 框图，右：VLM 结果面板）
    Compare/summary.csv                   每图一行指标，可直接用 Excel 画图
    Compare/summary.json                  总体指标
    Compare/report.md                     人看的对比报告（Markdown 表格）

用法：
    python Code/compare.py --download-only              # 只下载 VLM 模型（约 4.3GB）
    python Code/compare.py --source Dataset/images/test/000000003661.jpg   # 单图对比
    python Code/compare.py --split val                 # 整个验证集（167 张）
    python Code/compare.py --split val --limit 10      # 先跑 10 张试水
    python Code/compare.py --split val --device cpu    # 没有可用显存时

依赖：ultralytics（方案一，已装）、transformers + accelerate（方案二，需装）
    pip install "transformers>=4.57" accelerate
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M  # noqa: E402

# ============================================================================
# 路径与常量
# ============================================================================
COMPARE_DIR = M.ROOT / "Compare"                      # 本次对比的全部产出
VLM_DIR = M.ROOT / ".cache" / "Qwen3-VL-2B-Instruct"  # VLM 权重缓存（不进 git）
PROMPT_FILE = M.ROOT / "prompts" / "count_items_coco.txt"   # 评测用（场景无关，见下）
PROMPT_FILE_DESK = M.ROOT / "prompts" / "count_items.txt"   # 真实桌面照片用（限定桌面场景）

VLM_REPO = "Qwen/Qwen3-VL-2B-Instruct"
HF_MIRRORS = ["https://hf-mirror.com", "https://huggingface.co"]  # 国内优先镜像
SKIP_FILES = {".gitattributes", "README.md", "LICENSE"}


# ============================================================================
# 一、VLM 模型下载（hf-mirror 优先，断点续传）
# ============================================================================
def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def _download_file(url: str, dst: Path, retries: int = 3) -> None:
    """带断点续传的下载，写到 dst.part 再改名。"""
    import requests

    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            pos = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={pos}-"} if pos else {}
            with requests.get(url, headers=headers, stream=True, timeout=120) as r:
                if r.status_code == 416:          # 已经下完
                    part.replace(dst)
                    return
                r.raise_for_status()
                # 服务端不认 Range 时从头下载
                if pos and r.status_code != 206:
                    pos = 0
                    part.unlink(missing_ok=True)
                content_range = r.headers.get("Content-Range")
                total = int(content_range.split("/")[-1]) if content_range else int(r.headers.get("Content-Length", 0))
                t0, last = time.time(), 0.0
                mode = "ab" if pos else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(4 * 1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        pos += len(chunk)
                        now = time.time()
                        if now - last > 5:
                            speed = pos / max(now - t0, 1e-6)
                            pct = pos / total * 100 if total else 0
                            print(f"      {pct:5.1f}%  {_human(pos)} / {_human(total)}  {_human(speed)}/s", flush=True)
                            last = now
            part.replace(dst)
            print(f"      [完成] {dst.name}  {_human(dst.stat().st_size)}")
            return
        except Exception as exc:  # noqa: BLE001
            print(f"      [警告] 第 {attempt} 次下载失败：{exc}")
            if attempt == retries:
                raise
            time.sleep(3)


def download_model(dest: Path = VLM_DIR) -> Path:
    """从 HF 镜像下载 Qwen3-VL-2B-Instruct 全部权重与配置文件。"""
    import requests

    files, base = None, None
    for mirror in HF_MIRRORS:
        try:
            r = requests.get(f"{mirror}/api/models/{VLM_REPO}", timeout=30)
            if r.ok:
                files = [s["rfilename"] for s in r.json().get("siblings", [])]
                base = mirror
                break
        except Exception as exc:  # noqa: BLE001
            print(f"[下载] 镜像 {mirror} 不可用：{exc}")
    if not files:
        raise SystemExit("无法获取模型文件列表，请检查网络/代理（HF_ENDPOINT 可用 hf-mirror.com）")

    files = [f for f in files if f not in SKIP_FILES and not f.startswith(".")]
    print(f"[下载] {VLM_REPO}：{len(files)} 个文件 -> {dest}")
    print(f"[下载] 使用镜像 {base}")
    for name in files:
        dst = dest / name
        if dst.exists() and dst.stat().st_size > 0:
            print(f"  [跳过] {name} ({_human(dst.stat().st_size)})")
            continue
        print(f"  [下载] {name}")
        _download_file(f"{base}/{VLM_REPO}/resolve/main/{name}?download=true", dst)
    print(f"[下载] 模型就绪：{dest}")
    return dest


# ============================================================================
# 二、视觉大模型（Qwen3-VL，transformers 本地推理）
# ============================================================================
class VLMClient:
    """把「图片 + 提示词」喂给 Qwen3-VL，拿回结构化物品清单。"""

    def __init__(self, model_dir: Path = VLM_DIR, device: str | None = None,
                 max_new_tokens: int = 256, max_side: int = 1024):
        if not (model_dir / "model.safetensors").exists() and not list(model_dir.glob("*.safetensors")):
            raise SystemExit(
                f"找不到 VLM 权重：{model_dir}\n先运行：python Code/compare.py --download-only"
            )
        try:
            import torch
            from transformers import AutoProcessor
        except ImportError as exc:
            raise SystemExit(
                "缺少依赖，请先安装：\n    pip install \"transformers>=4.57\" accelerate"
            ) from exc

        # 兼容不同 transformers 版本的模型类
        model_cls = None
        try:
            from transformers import Qwen3VLForConditionalGeneration as model_cls  # type: ignore
        except Exception:  # noqa: BLE001
            try:
                from transformers import AutoModelForImageTextToText as model_cls  # type: ignore
            except Exception as exc:  # noqa: BLE001
                raise SystemExit(f"当前 transformers 不支持 Qwen3-VL：{exc}\n请升级：pip install -U transformers") from exc

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens
        self.max_side = max_side
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        print(f"[VLM] 加载 {model_dir.name}（device={self.device}）...", flush=True)
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(str(model_dir))
        device_map = {"": self.device}   # 整模型放到目标设备（"cuda" / "cpu"）
        try:
            self.model = model_cls.from_pretrained(
                str(model_dir), dtype=dtype, device_map=device_map, low_cpu_mem_usage=True)
        except TypeError:  # 老版本参数名是 torch_dtype
            self.model = model_cls.from_pretrained(
                str(model_dir), torch_dtype=dtype, device_map=device_map, low_cpu_mem_usage=True)
        self.model.eval()
        print(f"[VLM] 加载完成，用时 {time.time() - t0:.1f}s", flush=True)

    def count_items(self, image_path: Path, prompt: str, max_new_tokens: int | None = None) -> tuple[str, float]:
        """返回 (模型原始输出文本, 耗时秒)。max_new_tokens 可覆盖默认预算（用于重试）。"""
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        img.thumbnail((self.max_side, self.max_side))   # 控制视觉 token 数量与显存

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": prompt},
            ],
        }]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[img], return_tensors="pt").to(self.device)

        t0 = time.time()
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens or self.max_new_tokens,
                                      do_sample=False)
        latency = time.time() - t0
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        raw = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
        return raw, latency


# ============================================================================
# 三、结果解析
# ============================================================================
def parse_json_block(raw: str) -> dict | None:
    """从模型输出里抠出第一个 JSON 对象（容忍 ```json 围栏和多余解释）。"""
    if not raw:
        return None
    text = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    # 找配对的大括号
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
                try:
                    return json.loads(text[start:i + 1])
                except Exception:  # noqa: BLE001
                    try:
                        return json.loads(re.sub(r",\s*}", "}", text[start:i + 1]))
                    except Exception:  # noqa: BLE001
                        return None
    return None


def _canon_class(name: str, class_names: list[str]) -> str | None:
    """把模型输出的自由类别名对齐到我们的 20 类（同义/复数/包含关系）。"""
    n = name.strip().lower().replace("_", " ").replace("-", " ")
    if n in class_names:
        return n
    for c in class_names:
        if n == c or n == c + "s" or n.rstrip("s") == c or c in n or n in c:
            return c
    return None


def vlm_to_counts(parsed: dict | None, class_names: list[str]) -> tuple[dict[str, int], int]:
    """把 VLM 的 JSON 转成 {类名: 数量}。返回 (计数, 无法归类的条目数)。"""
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
            canon = _canon_class(name, class_names)
            if canon is None:
                dropped += 1
                continue
            counts[canon] = counts.get(canon, 0) + max(num, 0)
    else:
        # 兼容 {"cup": 2, "book": 1} 这种扁平格式
        for k, v in parsed.items():
            if isinstance(v, (int, float)):
                canon = _canon_class(str(k), class_names)
                if canon:
                    counts[canon] = counts.get(canon, 0) + int(v)
                else:
                    dropped += 1
    return counts, dropped


# ============================================================================
# 四、YOLO 侧计数 与 标注 GT 计数
# ============================================================================
def gt_counts(label_path: Path, class_names: list[str]) -> dict[str, int]:
    """从 YOLO 标注文件读出该图各类别的真实数量（人工标注 = 评测基准）。"""
    counts: Counter = Counter()
    if label_path.exists():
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


def yolo_predict(model, image_path: Path, conf: float, imgsz: int, device) -> tuple[dict[str, int], float, list]:
    """跑 YOLO，返回 (按类计数, 耗时秒, 检测框列表)。"""
    t0 = time.time()
    result = model.predict(source=str(image_path), imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    latency = time.time() - t0
    names = result.names if isinstance(result.names, dict) else M.CLASS_NAMES
    dets: list[dict] = []
    counts: Counter = Counter()
    if result.boxes is not None and len(result.boxes):
        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        cls = result.boxes.cls.detach().cpu().numpy().astype(int)
        confs = result.boxes.conf.detach().cpu().numpy()
        for (x1, y1, x2, y2), c, p in zip(xyxy, cls, confs):
            name = names.get(int(c), str(c))
            counts[name] += 1
            dets.append({"class_name": name, "confidence": round(float(p), 3),
                         "bbox_xyxy": [round(float(x1), 1), round(float(y1), 1),
                                       round(float(x2), 1), round(float(y2), 1)]})
    return dict(counts), latency, dets


# ============================================================================
# 五、并排对比图
# ============================================================================
def make_side_by_side(yolo_img, vlm_counts: dict, yolo_counts: dict, gt: dict,
                      vlm_raw: str, out_path: Path, title: str) -> None:
    """左：YOLO 检测框图；右：VLM 结果面板 + 三方计数对照。"""
    from PIL import Image, ImageDraw, ImageFont

    left = Image.fromarray(yolo_img[:, :, ::-1])          # BGR -> RGB
    W = 900
    left = left.resize((W, int(left.height * W / left.width)), Image.LANCZOS)

    def font(size):
        # 优先用系统里的中文字体（微软雅黑/黑体），否则中文会显示成方框
        for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc",
                  r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\Deng.ttf",
                  str(M.ROOT / ".cache" / "ultralytics" / "Ultralytics" / "Arial.ttf"),
                  r"C:\Windows\Fonts\arial.ttf"):
            if Path(p).exists():
                try:
                    return ImageFont.truetype(str(p), size)
                except Exception:  # noqa: BLE001
                    continue
        return ImageFont.load_default()

    classes = sorted(set(gt) | set(vlm_counts) | set(yolo_counts))
    row_h = 22
    panel_h = max(left.height, 140 + row_h * (len(classes) + 1) + 90)
    canvas = Image.new("RGB", (W * 2 + 20, panel_h), (250, 250, 250))
    canvas.paste(left, (0, 0))
    draw = ImageDraw.Draw(canvas)
    x0 = W + 30
    y = 16
    f_title, f_body = font(20), font(16)
    draw.text((x0, y), "方案二：Qwen3-VL-2B（VLM）", fill=(20, 20, 20), font=f_title)
    y += 32
    draw.text((x0, y), f"{title}", fill=(90, 90, 90), font=f_body)
    y += 30
    header = f"{'class':<14}{'YOLO':>6}{'VLM':>6}{'GT':>6}"
    draw.text((x0, y), header, fill=(40, 40, 40), font=f_body)
    y += row_h
    for c in classes:
        line = f"{c:<14}{yolo_counts.get(c, 0):>6}{vlm_counts.get(c, 0):>6}{gt.get(c, 0):>6}"
        color = (180, 40, 40) if vlm_counts.get(c, 0) != gt.get(c, 0) else (30, 120, 30)
        draw.text((x0, y), line, fill=color, font=f_body)
        y += row_h
    y += 8
    draw.text((x0, y), f"VLM 原始输出（截断）：", fill=(40, 40, 40), font=f_body)
    y += row_h
    snippet = vlm_raw.replace("\n", " ")[:220]
    for i in range(0, len(snippet), 90):
        draw.text((x0, y), snippet[i:i + 90], fill=(110, 110, 110), font=f_body)
        y += row_h
    canvas.save(out_path, quality=90)


# ============================================================================
# 六、对比一个样本
# ============================================================================
def compare_one(image_path: Path, label_path: Path, yolo_model, vlm: VLMClient, prompt: str,
                class_names: list[str], args, out_dir: Path) -> dict:
    gt = gt_counts(label_path, class_names)
    yolo_cnt, yolo_ms, dets = yolo_predict(yolo_model, image_path, args.conf, args.imgsz, args.device)
    vlm_raw, vlm_ms = vlm.count_items(image_path, prompt)
    parsed = parse_json_block(vlm_raw)
    json_retry = False
    # JSON 被截断/格式坏掉时（复杂场景输出会很长），可选地放大 token 预算重试一次
    # 默认关闭：实测大多数失败是「目标太多、输出超长」，重试代价大且救不回来
    if parsed is None and getattr(args, "json_retry", False):
        retry_raw, retry_ms = vlm.count_items(image_path, prompt, max_new_tokens=vlm.max_new_tokens * 2)
        vlm_ms += retry_ms
        retry_parsed = parse_json_block(retry_raw)
        if retry_parsed is not None:
            parsed, vlm_raw, json_retry = retry_parsed, retry_raw, True
    vlm_cnt, dropped = vlm_to_counts(parsed, class_names)

    rec = {
        "image": image_path.name,
        "split": args.split or "single",
        "gt_counts": gt,
        "gt_total": sum(gt.values()),
        "yolo_counts": yolo_cnt,
        "yolo_total": sum(yolo_cnt.values()),
        "yolo_latency_ms": round(yolo_ms * 1000, 1),
        "yolo_detections": dets,
        "vlm_counts": vlm_cnt,
        "vlm_total": sum(vlm_cnt.values()),
        "vlm_latency_ms": round(vlm_ms * 1000, 1),
        "vlm_json_ok": parsed is not None,
        "vlm_json_retry": json_retry,
        "vlm_unmapped_items": dropped,
        "vlm_raw": vlm_raw,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{image_path.stem}.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.save_images:
        try:
            pred = yolo_model.predict(source=str(image_path), imgsz=args.imgsz, conf=args.conf,
                                      device=args.device, verbose=False)[0]
            make_side_by_side(pred.plot(line_width=2), vlm_cnt, yolo_cnt, gt, vlm_raw,
                              out_dir / f"{image_path.stem}.jpg", f"{image_path.name}  (conf={args.conf})")
        except Exception as exc:  # noqa: BLE001
            print(f"  [警告] 对比图生成失败：{exc}")

    mark = "OK " if rec["vlm_json_ok"] else "JSON×"
    print(f"  {image_path.name}  GT={rec['gt_total']:2d} | YOLO={rec['yolo_total']:2d} ({yolo_ms:.2f}s) "
          f"| VLM={rec['vlm_total']:2d} ({vlm_ms:.1f}s) [{mark}]", flush=True)
    return rec


# ============================================================================
# 七、汇总统计与报告
# ============================================================================
def summarize(records: list[dict], class_names: list[str], split: str) -> dict:
    def side_metrics(key: str):
        counts_key = f"{key}_counts"           # yolo_counts / vlm_counts
        tp = fp = fn = 0
        per_class = {c: {"tp": 0, "fp": 0, "fn": 0} for c in class_names}
        for rec in records:
            for c in class_names:
                gt = rec["gt_counts"].get(c, 0)
                pred = rec[counts_key].get(c, 0)
                hit = min(gt, pred)
                tp += hit
                fp += max(pred - gt, 0)
                fn += max(gt - pred, 0)
                per_class[c]["tp"] += hit
                per_class[c]["fp"] += max(pred - gt, 0)
                per_class[c]["fn"] += max(gt - pred, 0)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        mae = sum(abs(rec[f"{key}_total"] - rec["gt_total"]) for rec in records) / max(len(records), 1)
        exact = sum(1 for rec in records if rec[counts_key] == rec["gt_counts"]) / max(len(records), 1)
        lats = sorted(rec[f"{key}_latency_ms"] for rec in records)
        lat = sum(lats) / max(len(lats), 1)
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
                "count_mae": round(mae, 3), "exact_match": round(exact, 4),
                "avg_latency_ms": round(lat, 1),
                "median_latency_ms": round(statistics.median(lats), 1) if lats else 0.0,
                "p90_latency_ms": round(lats[int(len(lats) * 0.9)] if lats else 0.0, 1),
                "per_class": per_class}

    yolo = side_metrics("yolo")
    vlm = side_metrics("vlm")
    agree = sum(1 for rec in records if rec["yolo_counts"] == rec["vlm_counts"]) / max(len(records), 1)
    summary = {
        "split": split,
        "num_images": len(records),
        "class_names": class_names,
        "yolo": yolo,
        "vlm": vlm,
        "yolo_vlm_same_counts_rate": round(agree, 4),
        "vlm_json_ok_rate": round(sum(1 for r in records if r["vlm_json_ok"]) / max(len(records), 1), 4),
        "vlm_json_retry_count": sum(1 for r in records if r.get("vlm_json_retry")),
        "vlm_unmapped_items": sum(r["vlm_unmapped_items"] for r in records),
        "gt_instances": sum(r["gt_total"] for r in records),
    }
    return summary


def write_outputs(records: list[dict], summary: dict, class_names: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1) 每图一行 CSV
    csv_path = out_dir / "summary.csv"
    fields = ["image", "gt_total", "yolo_total", "vlm_total", "yolo_abs_err", "vlm_abs_err",
              "yolo_latency_ms", "vlm_latency_ms", "vlm_json_ok", "vlm_unmapped_items"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rec in records:
            w.writerow({
                "image": rec["image"], "gt_total": rec["gt_total"],
                "yolo_total": rec["yolo_total"], "vlm_total": rec["vlm_total"],
                "yolo_abs_err": abs(rec["yolo_total"] - rec["gt_total"]),
                "vlm_abs_err": abs(rec["vlm_total"] - rec["gt_total"]),
                "yolo_latency_ms": rec["yolo_latency_ms"], "vlm_latency_ms": rec["vlm_latency_ms"],
                "vlm_json_ok": rec["vlm_json_ok"], "vlm_unmapped_items": rec["vlm_unmapped_items"],
            })
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2) Markdown 报告
    y, v = summary["yolo"], summary["vlm"]
    lines = [
        f"# 方案一(YOLO) vs 方案二(Qwen3-VL-2B) 对比报告",
        "",
        f"- 评测集：`{summary['split']}` 共 **{summary['num_images']}** 张图，人工标注实例 **{summary['gt_instances']}** 个",
        f"- 评测基准：YOLO 格式标注（GT）；指标口径：按类计数 TP=min(pred,gt)、FP=max(pred-gt,0)、FN=max(gt-pred,0)",
        f"- VLM JSON 解析成功率：**{summary['vlm_json_ok_rate']:.1%}**；无法归类条目：{summary['vlm_unmapped_items']}",
        "",
        "## 总体对比",
        "",
        "| 指标 | YOLO (yolov8n) | VLM (Qwen3-VL-2B) |",
        "|---|---|---|",
        f"| 计数精确率 Precision | {y['precision']:.4f} | {v['precision']:.4f} |",
        f"| 计数召回率 Recall | {y['recall']:.4f} | {v['recall']:.4f} |",
        f"| 计数 F1 | {y['f1']:.4f} | {v['f1']:.4f} |",
        f"| 总数平均绝对误差 MAE | {y['count_mae']:.3f} | {v['count_mae']:.3f} |",
        f"| 逐图完全答对率 | {y['exact_match']:.1%} | {v['exact_match']:.1%} |",
        f"| 平均单图耗时（均值） | {y['avg_latency_ms']:.0f} ms | {v['avg_latency_ms']:.0f} ms |",
        f"| 单图耗时（中位数） | {y['median_latency_ms']:.0f} ms | {v['median_latency_ms']:.0f} ms |",
        f"| 单图耗时（P90） | {y['p90_latency_ms']:.0f} ms | {v['p90_latency_ms']:.0f} ms |",
        "",
        f"两方案按类计数完全一致的图片比例：**{summary['yolo_vlm_same_counts_rate']:.1%}**",
        "",
        "## 逐类对比",
        "",
        "| 类别 | YOLO P | YOLO R | VLM P | VLM R | GT 实例 |",
        "|---|---|---|---|---|---|",
    ]
    for c in class_names:
        yc, vc = y["per_class"][c], v["per_class"][c]
        yp = yc["tp"] / (yc["tp"] + yc["fp"]) if yc["tp"] + yc["fp"] else 0
        yr = yc["tp"] / (yc["tp"] + yc["fn"]) if yc["tp"] + yc["fn"] else 0
        vp = vc["tp"] / (vc["tp"] + vc["fp"]) if vc["tp"] + vc["fp"] else 0
        vr = vc["tp"] / (vc["tp"] + vc["fn"]) if vc["tp"] + vc["fn"] else 0
        lines.append(f"| {c} | {yp:.2f} | {yr:.2f} | {vp:.2f} | {vr:.2f} | {yc['tp'] + yc['fn']} |")

    # 误差最大的 10 张
    worst = sorted(records, key=lambda r: abs(r["vlm_total"] - r["gt_total"]), reverse=True)[:10]
    lines += ["", "## VLM 计数误差最大的 10 张图", "",
              "| 图片 | GT | YOLO | VLM | VLM 原始输出(截断) |", "|---|---|---|---|---|"]
    for rec in worst:
        raw = rec["vlm_raw"].replace("\n", " ").replace("|", "/")[:80]
        lines.append(f"| {rec['image']} | {rec['gt_total']} | {rec['yolo_total']} | {rec['vlm_total']} | {raw} |")
    lines += ["", "## 结论要点", "",
              f"- 平均值上，YOLO 的计数 MAE {y['count_mae']:.2f} vs VLM {v['count_mae']:.2f}；F1 {y['f1']:.3f} vs {v['f1']:.3f}。",
              f"- 速度上，YOLO 中位 {y['median_latency_ms']:.0f}ms/图，VLM 中位 {v['median_latency_ms']:.0f}ms/图，"
              f"VLM 慢约 {v['median_latency_ms'] / max(y['median_latency_ms'], 1):.0f} 倍（均值受极个别复杂场景长输出拉高）。",
              "- VLM 的优势：无需训练即可识别开放类别、能给出语义描述；劣势：计数不稳定、对遮挡/堆叠易漏记或重复计数、类别名需要对齐。",
              "- YOLO 的优势：快、稳定、类别固定；劣势：只能识别 20 个训练类别，需要标注与训练。"]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[输出] {csv_path}\n[输出] {out_dir / 'summary.json'}\n[输出] {out_dir / 'report.md'}")


# ============================================================================
# 八、主流程
# ============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="方案一 YOLO vs 方案二 VLM 的逐图对比")
    p.add_argument("--source", type=str, default="", help="单张图片路径（与 --split 二选一）")
    p.add_argument("--split", type=str, default="", choices=["", "val", "test", "train"],
                   help="整个数据集划分，如 val / test")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 张（调试用）")
    p.add_argument("--conf", type=float, default=0.25, help="YOLO 置信度阈值")
    p.add_argument("--imgsz", type=int, default=640, help="YOLO 推理尺寸")
    p.add_argument("--device", type=str, default="", help="YOLO 设备，如 0 / cpu；VLM 跟随")
    p.add_argument("--weights", type=str, default=str(M.MODEL_DIR / "best.pt"), help="YOLO 权重")
    p.add_argument("--vlm-model", type=str, default=str(VLM_DIR), help="VLM 权重目录")
    p.add_argument("--max-new-tokens", type=int, default=384, help="VLM 最大生成 token 数")
    p.add_argument("--json-retry", action="store_true",
                   help="JSON 解析失败时放大 token 重试（更慢；复杂场景可开）")
    p.add_argument("--max-side", type=int, default=1024, help="送进 VLM 的图片最长边")
    p.add_argument("--prompt", type=str, default=str(PROMPT_FILE),
                   help="VLM 提示词文件；默认评测版(count_items_coco.txt)，真实桌面照片可换 prompts/count_items.txt")
    p.add_argument("--out", type=str, default=str(COMPARE_DIR), help="输出目录")
    p.add_argument("--save-images", action="store_true", default=True, help="生成并排对比图（默认开）")
    p.add_argument("--no-images", dest="save_images", action="store_false", help="不生成对比图")
    p.add_argument("--download-only", action="store_true", help="只下载 VLM 模型")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out)
    class_names = M.CLASS_NAMES

    if args.download_only:
        download_model(Path(args.vlm_model))
        return 0

    if not Path(args.weights).exists():
        print(f"[错误] 找不到 YOLO 权重：{args.weights}\n请先训练：python Code/train.py")
        return 1
    prompt = Path(args.prompt).read_text(encoding="utf-8")
    device = args.device.strip() or None

    # ---- 收集待对比图片 ----
    if args.source:
        src = Path(args.source)
        if not src.exists():
            print(f"[错误] 找不到图片：{src}")
            return 1
        if src.is_dir():
            images = sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            label_dir = None
        else:
            images = [src]
            label_dir = M.DATASET_DIR / "labels" / (args.split or "val")
    elif args.split:
        img_dir = M.DATASET_DIR / "images" / args.split
        label_dir = M.DATASET_DIR / "labels" / args.split
        if not img_dir.is_dir():
            print(f"[错误] 找不到划分目录：{img_dir}")
            return 1
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    else:
        print("[错误] 需要 --source 或 --split（例如 --split val）")
        return 1

    if args.limit:
        images = images[: args.limit]
    per_image_dir = out_dir / "per_image"
    print(f"[对比] 共 {len(images)} 张图 -> {per_image_dir}")

    # ---- 加载两个模型 ----
    print("[YOLO] 加载权重 ...", flush=True)
    yolo_model = M.load_trained_model(args.weights)
    vlm = VLMClient(Path(args.vlm_model), device=device,
                    max_new_tokens=args.max_new_tokens, max_side=args.max_side)

    # ---- 逐图对比 ----
    records: list[dict] = []
    t_all = time.time()
    for i, img in enumerate(images, 1):
        print(f"[{i}/{len(images)}]", end="", flush=True)
        if label_dir is None:
            label = Path("")   # 无标注：GT 为空
        else:
            label = label_dir / f"{img.stem}.txt"
        try:
            records.append(compare_one(img, label, yolo_model, vlm, prompt, class_names, args, per_image_dir))
        except Exception as exc:  # noqa: BLE001
            print(f"  [跳过] {img.name}: {exc}")

    if not records:
        print("[错误] 没有成功对比任何图片")
        return 1

    # ---- 汇总 ----
    summary = summarize(records, class_names, args.split or "single")
    write_outputs(records, summary, class_names, out_dir)

    y, v = summary["yolo"], summary["vlm"]
    print("\n" + "=" * 64)
    print(f"对比完成：{len(records)} 张图，总耗时 {(time.time() - t_all) / 60:.1f} 分钟")
    print(f"  计数 F1        : YOLO {y['f1']:.3f}  vs  VLM {v['f1']:.3f}")
    print(f"  总数 MAE       : YOLO {y['count_mae']:.2f}  vs  VLM {v['count_mae']:.2f}")
    print(f"  逐图完全答对率 : YOLO {y['exact_match']:.1%}  vs  VLM {v['exact_match']:.1%}")
    print(f"  平均耗时       : YOLO {y['avg_latency_ms']:.0f}ms  vs  VLM {v['avg_latency_ms']:.0f}ms")
    print(f"  VLM JSON 成功率: {summary['vlm_json_ok_rate']:.1%}")
    print(f"  输出目录       : {out_dir}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
