# YOLOvsMODEL —— 桌面物品识别：YOLO 方案 vs 视觉大模型方案

> 灵境后端二阶段（AI 方向）考核项目。同一组输入、同一批桌面图片，用两种方案解决
> 「桌面物品清点」问题并对比：
> - **方案一（本仓库已实现）**：YOLOv8 目标检测 —— 定位 + 计数
> - **方案二（后续实现）**：视觉大模型（Qwen3-VL 等）—— 生成物品清单 + 描述，与方案一逐图对比

## 1. 项目结构

```
YOLOvsMODEL/
├── Code/
│   ├── prepare_dataset.py   # 制备数据集：COCO → YOLO 格式，划分 train/val/test
│   ├── model.py             # 模型定义：构建/加载 YOLOv8、路径与类别表
│   ├── train.py             # 训练：15 轮，逐轮记录耗时/损失/准确率，画曲线，存权重
│   └── test.py              # 推理：传图片路径 → 返回一张画好检测框的图片
├── Dataset/                 # 数据集（脚本自动生成，不入库）
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   ├── data.yaml
│   └── stats.json
├── Model/                   # 训练产物（不入库）
│   ├── best.pt              # 最佳权重（train.py 自动复制到这里）
│   └── last.pt              # 最近一轮权重
├── Results/                 # 训练日志、曲线、推理结果（不入库）
│   ├── train_log.csv        # 每轮耗时 / 训练损失 / 验证损失 / 准确率(mAP)
│   ├── train_summary.json   # 训练总耗时、最佳指标
│   ├── curves/              # loss_curves.png、accuracy_curves.png、epoch_time.png
│   ├── test_metrics.json    # 测试集独立评估结果
│   ├── test_per_class.csv   # 测试集逐类指标
│   └── predict/             # test.py 输出的框图 + json
├── env/                     # environment.yml / requirements.txt
├── docs/                    # 考核要求解读与环境选型
└── prompts/                 # 视觉大模型用的结构化提示词
```

## 2. 环境

RTX 50 系（Blackwell / sm_120）**必须**用 cu128 或更新的 PyTorch 轮子：

```powershell
conda create -n desk-yolo python=3.11 -y
conda activate desk-yolo
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r env/requirements.txt

# 验证 GPU
python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
```

## 3. 快速开始

```powershell
# ① 制备数据集（下载 COCO val2017 + 标注，筛 20 类桌面物品，8:1:1 划分）
python Code/prepare_dataset.py

# ② 训练（默认 15 轮、yolov8n、imgsz=640）
python Code/train.py

# ③ 推理：传图片路径，得到画好框的图片
python Code/test.py --source D:\photos\desk.jpg
#   → Results/predict/desk_pred.jpg
```

## 4. 数据集

- 来源：**COCO 2017 val2017**（官方下载，约 778MB 图片 + 241MB 标注），筛选出
  **COCO 桌面 20 类子集**，再按 `8:1:1` 划分 train / val / test（随机种子 42，可复现）。
- 实际规模（已生成，共 243MB）：**1677 张图 / 7104 个标注实例**
  - train 1341 张（5667 实例）· val 167 张（744 实例）· test 169 张（693 实例）
- 类别：`cup, bottle, wine glass, bowl, fork, knife, spoon, laptop, mouse, keyboard,
  cell phone, book, clock, scissors, vase, potted plant, remote, tv, toothbrush, hair drier`
- 只保留「含目标类别」的图片，标注转成 YOLO 归一化格式（`class cx cy w h`），
  标签文件名与图片名严格一致。
- ⚠️ **长尾提示**：`book 1129 / bottle 1013 / cup 895` 实例最多，而
  `toothbrush 57 / scissors 36 / hair drier 11` 实例极少，这几类的 mAP 会接近 0，
  写报告时当作「长尾类别分析」即可。想更均衡可精简类别后重跑：
  `python Code/prepare_dataset.py --classes cup,bottle,bowl,book,laptop,mouse,keyboard,"cell phone",remote,scissors,vase,"potted plant",tv --ratio 0.7 0.15 0.15`
- 想换划分比例：`python Code/prepare_dataset.py --ratio 0.7 0.15 0.15`
- 下载走系统代理很慢时脚本已默认**强制直连**；需要代理请加 `--proxy http://127.0.0.1:7890`
- 数据量偏小（只有 val2017），想涨点可把 COCO train2017 也纳入（18GB，较慢），
  或在此基础上补拍桌面照片做增量训练。

## 5. 训练日志说明

`Results/train_log.csv` 每轮一行，训练中断也不丢：

| 字段 | 含义 |
|---|---|
| `epoch` | 轮次 |
| `time_sec` | 本轮训练 + 验证耗时（秒） |
| `train_total_loss` / `train_box_loss` / `train_cls_loss` / `train_dfl_loss` | 训练集平均损失 |
| `val_box_loss` / `val_cls_loss` / `val_dfl_loss` | 验证集损失 |
| `val_precision` / `val_recall` | 精确率 / 召回率 |
| `val_map50` / `val_map50_95` | **mAP50 即检测任务的「准确率」**，mAP50-95 为更严格指标 |

> 目标检测没有分类任务那种「准确率」，业界统一用 mAP 衡量，所以日志里的
> 「准确率」= mAP50。训练集只统计损失（训练集每次都在拟合，算准确率没有意义）。
> 训练结束后会在**测试集**上做一次独立评估（`Results/test_metrics.json`），
> 测试集不参与任何调参，避免数据泄漏。

曲线：`Results/curves/loss_curves.png`、`accuracy_curves.png`、`epoch_time.png`
（Ultralytics 自带的 results.png / confusion_matrix.png 在 `Results/train_*/` 下）。

## 6. 推理输出

```powershell
python Code/test.py --source 图片路径 [--conf 0.3] [--weights Model/best.pt] [--show]
python Code/test.py --source 图片目录        # 批量
python Code/test.py --source 0               # 摄像头，按 q 退出
```

输出 `Results/predict/<图片名>_pred.jpg`（画好框 + 左上角清点面板）和同名 `.json`
（每个框的类别、置信度、坐标，以及各类别计数）。

代码里也能直接调：

```python
from Code.test import predict_image
info = predict_image(r"D:\photos\desk.jpg")
print(info["image"])    # 画好框的图片路径
print(info["counts"])   # {'cup': 2, 'book': 1}
```

## 7. 后续（方案二：视觉大模型）

- 用 Ollama 本地跑 Qwen3-VL，按 `prompts/count_items.txt` 约束输出 JSON 清单；
- 与 `Results/predict/*.json` 的 YOLO 计数逐图对比：计数 MAE、按类 P/R/F1、耗时、稳定性；
- 在 Gradio 页面上并排展示两套结果。

## 8. 参考

- 考核要求解读与环境选型：[`docs/01-考核要求解读与环境选型指南.md`](docs/01-考核要求解读与环境选型指南.md)
- 训练操作手册（含实测结果）：[`docs/02-训练操作手册.md`](docs/02-训练操作手册.md)
- 更新记录：[`CHANGELOG.md`](CHANGELOG.md)
- Ultralytics YOLOv8 文档：<https://docs.ultralytics.com/models/yolov8/>
- COCO 数据集：<https://cocodataset.org>
