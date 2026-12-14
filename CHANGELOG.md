# 更新记录（CHANGELOG）

本项目遵循「按功能/按实验小步提交」，每完成一个可验证的里程碑就记录一条。
格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

---

## [v0.1.0] - 2026-12-14 —— 首次打通「数据集 → 训练 → 推理」闭环

本次更新把 YOLOv8 方案从零跑通：COCO 数据集制备 + 训练/推理三个代码模块 +
训练日志与曲线 + 15 轮实测结果。**方案二（视觉大模型对比）尚未开始。**

### 新增

| 文件 | 说明 |
|---|---|
| `Code/prepare_dataset.py` | 数据集制备：下载 COCO val2017（778MB）+ 标注（241MB），筛出**桌面 20 类**，按 `8:1:1` 划分 train/val/test，输出 YOLO 格式标签 + `data.yaml` + `stats.json`；支持断点续传、强制直连（不走系统代理）、`--classes` / `--ratio` / `--proxy` 自定义 |
| `Code/model.py` | 模型定义与项目常量：构建 `yolov8n`（可换 s/m）、加载 `Model/best.pt`、从 `data.yaml` 动态读取类别表、数据集自检 |
| `Code/train.py` | 训练脚本：默认 **15 轮**，逐轮记录**耗时 / 训练损失(box,cls,dfl) / 验证损失 / P / R / mAP50 / mAP50-95** 写入 CSV；自动绘制损失曲线、准确率曲线、每轮耗时图；权重复制到 `Model/`；训练结束在 **test 集**做一次独立评估 |
| `Code/test.py` | 推理脚本：**传图片路径 → 返回画好检测框的图片**（左上角附各类别清点面板）+ 同名 JSON（每个框的类别/置信度/坐标 + 类别计数）；支持单图 / 目录批量 / 视频 / 摄像头 |
| `docs/02-训练操作手册.md` | 从装 Miniconda、装 cu128 PyTorch 到训练、看结果、推理、排错的完整手册，含本机实测数据 |
| `env/environment.yml`、`env/requirements.txt` | 环境与依赖模板（RTX 50 系必须 cu128） |
| `prompts/count_items.txt` | 方案二（视觉大模型）用的结构化清点提示词，类别表与 YOLO 的 20 类严格对齐 |

### 修复

| 问题 | 修复 |
|---|---|
| 标签文件名用 COCO image id，与图片名（12 位补零）不一致，Ultralytics 会找不到标签、把全部图片当无标注背景图 | 改为用图片文件名 stem 命名标签，并已重建数据集验证一一对应 |
| Python 默认走系统代理下载 COCO，速度只有几 KB/s 且会卡死 | 下载器改为**强制直连**（实测 2.6MB/s），需要代理时用 `--proxy` |
| Ultralytics 8.4 起 `trainer.loss_items` 是 `dict`（旧版是 tensor），日志回调报 `AttributeError` | 日志器同时兼容 dict / tensor 两种结构，并按名称取 box/cls/dfl |
| 训练结束后会多触发一次 `on_fit_epoch_end`，导致 CSV 多一行/覆盖最后一行 | 按总轮数 + 已记录轮次过滤 |

### 实测结果

| 项目 | 结果 |
|---|---|
| 环境 | RTX 5070 Laptop 8GB / torch 2.11.0+cu128 / ultralytics 8.4.236 / Python 3.11.18 |
| 数据 | COCO val2017 筛 20 类：1677 图 / 7104 实例（train 1341 · val 167 · test 169） |
| 训练 | 15 轮，总耗时 **4.1 分钟**（16.5 秒/轮），显存峰值 2.53GB |
| 最佳验证 | mAP50 **0.4128** / mAP50-95 0.2808（出现在**第 1 轮**） |
| 测试集 | P 0.5923 / R 0.3523 / **mAP50 0.4156** / mAP50-95 0.2953 |
| 单图推理 | 预处理 1.1ms + 推理 3.9ms + 后处理 0.7ms |

### 已知问题

- **过拟合**：验证损失第 1 轮后持续上升，最佳轮次为第 1 轮 → 数据量（1341 图）是瓶颈。
  下一步尝试：`--epochs 5`、`--arch yolov8s.pt`、冻结骨干微调、补充 COCO train2017 / 自采照片。
- **长尾类别**：`hair drier`（3 个测试实例）、`remote`、`book` 的 mAP 很低，属数据分布问题，
  报告里作为长尾类别分析。
- 数据集与权重不进 git（`Dataset/`、`Model/`、`Results/`、`.cache/` 已忽略），
  克隆后需依次运行 `prepare_dataset.py` 和 `train.py` 复现。

### 如何复现

```powershell
conda activate desk-yolo
cd C:\Users\Lenovo\Desktop\YOLOvsMODEL
python Code/prepare_dataset.py     # 生成 Dataset/（约 1GB 下载）
python Code/train.py --epochs 15   # 训练 15 轮 → Model/best.pt + Results/
python Code/test.py --source <图片路径>
```

---

## 计划中（未实现）

- **方案二**：Ollama + Qwen3-VL 本地视觉大模型，按 `prompts/count_items.txt` 输出结构化物品清单，
  与 YOLO 的 `Results/predict/*.json` 逐图对比（计数 MAE、按类 P/R/F1、耗时、稳定性）
- Gradio 双栏对比页面（同一张图，左右并排两套方案结果）
- COCO train2017 扩充 / 自采桌面数据 / 半自动标注流程
- 测试集逐图计数误差分析报告
