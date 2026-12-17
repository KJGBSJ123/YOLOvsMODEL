"""并排对比图（PIL 绘制）：左 = YOLO 检测框图，右 = VLM 结果面板（English 文案，不依赖中文字体）。

这样在 Linux 容器里无需安装 CJK 字体也能正常出图；页面本身的中文由浏览器字体渲染。
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _font(size: int):
    """按优先级找一个可用的 TrueType 字体（matplotlib 自带 DejaVuSans 最稳）。"""
    candidates: list[Path] = []
    try:
        import matplotlib
        ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        candidates += [ttf / "DejaVuSans.ttf"]
    except Exception:  # noqa: BLE001
        pass
    candidates += [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
    ]
    for p in candidates:
        try:
            if p.exists():
                return ImageFont.truetype(str(p), size)
        except Exception:  # noqa: BLE001
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # 旧 Pillow
        return ImageFont.load_default()


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=font) > max_width and cur:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def make_side_by_side(yolo_bgr, vlm_counts: dict, yolo_counts: dict, gt: dict,
                      vlm_raw: str, out_path: Path, title: str = "",
                      vlm_error: str | None = None, total_ms: float | None = None) -> Path:
    """生成并排对比图并保存为 out_path（jpg）。yolo_bgr 为 Ultralytics plot() 的 BGR 数组。"""
    import numpy as np

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    left = Image.fromarray(np.asarray(yolo_bgr)[:, :, ::-1])   # BGR -> RGB
    W = 900
    left = left.resize((W, max(1, int(left.height * W / left.width))), Image.LANCZOS)

    classes = sorted(set(gt) | set(vlm_counts) | set(yolo_counts))
    row_h = 25
    panel_h = max(left.height, 185 + row_h * (len(classes) + 2) + 150)
    canvas = Image.new("RGB", (W * 2 + 24, panel_h), (247, 249, 252))
    canvas.paste(left, (0, 0))
    draw = ImageDraw.Draw(canvas)
    x0, y = W + 32, 18
    f_title, f_body, f_small = _font(23), _font(17), _font(14)

    draw.text((x0, y), "Scheme 2: VLM (API)", fill=(24, 24, 24), font=f_title)
    y += 36
    if title:
        draw.text((x0, y), title, fill=(95, 95, 105), font=f_small)
        y += 26
    meta = []
    if total_ms is not None:
        meta.append(f"total {total_ms / 1000:.1f}s")
    if vlm_error:
        meta.append("VLM failed")
    if meta:
        draw.text((x0, y), " | ".join(meta), fill=(120, 80, 60), font=f_small)
        y += 28
    draw.text((x0, y), f"{'class':<14}{'YOLO':>6}{'VLM':>6}{'GT':>6}", fill=(45, 45, 45), font=f_body)
    y += row_h
    for c in classes:
        gy = gt.get(c) if gt else None
        gv = str(gy) if gy is not None else "-"
        vv = vlm_counts.get(c, 0)
        color = (190, 45, 45) if (gt and vv != gt.get(c, 0)) else (30, 115, 55)
        draw.text((x0, y), f"{c:<14}{yolo_counts.get(c, 0):>6}{vv:>6}{gv:>6}", fill=color, font=f_body)
        y += row_h
    gt_total = sum(gt.values()) if gt else None
    draw.text((x0, y), f"{'TOTAL':<14}{sum(yolo_counts.values()):>6}{sum(vlm_counts.values()):>6}"
                       f"{(str(gt_total) if gt_total is not None else '-'):>6}",
              fill=(20, 20, 20), font=f_body)
    y += row_h + 10
    draw.text((x0, y), "VLM raw output:", fill=(45, 45, 45), font=f_body)
    y += row_h
    if vlm_error:
        for line in _wrap(draw, f"ERROR: {vlm_error}", f_small, W - 70):
            draw.text((x0, y), line, fill=(170, 50, 50), font=f_small)
            y += 21
    else:
        snippet = (vlm_raw or "(empty)").replace("\n", " ")
        for line in _wrap(draw, snippet, f_small, W - 70)[:7]:
            draw.text((x0, y), line, fill=(105, 105, 115), font=f_small)
            y += 21

    canvas.save(out_path, quality=90)
    return out_path
