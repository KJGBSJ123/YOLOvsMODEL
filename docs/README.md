# YOLOvsMODEL —— 桌面物品识别：YOLO 方案 vs 视觉大模型方案

> 灵境后端二阶段（AI 方向）考核项目。同一组输入、同一批图片，用两种方案解决
> 「桌面物品清点」问题并对比：
> - **方案一**：YOLOv8 目标检测 —— 定位 + 计数（快、稳定、需训练）
> - **方案二**：视觉大模型 Qwen3-VL-2B —— 零样本生成物品清单（开放类别、能描述）
> - **对比**：在验证集 167 张图上逐图比较两种输出，结果见 `../Compare/report.md`（运行后生成）
> - **演示**：Gradio 并排对比页面（`../Code/app.py`）

> 本文件在 `docs/` 下（项目根目录只保留文件夹）。仓库结构见下。

## 1. 项目结构

```
YOLOvsMODEL/
├── Code/                       # 程序源码
│   ├── prepare_dataset.py      # 制备数据集：COCO → YOLO 格式，划分 train/val/test
│   ├── model.py                # 模型定义：构建/加载 YOLOv8、路径与类别表
│   ├── train.py                # 训练：15 轮，逐轮记录耗时/损失/准确率，画曲线，存权重
│   ├── test.py                 # 推理：传图片路径 → 返回一张画好检测框的图片
│   ├── compare.py              # 方案二 + 对比：Qwen3-VL 清点 vs YOLO 计数（本地离线版）
│   ├── app.py                  # 第二阶段 Gradio 页面（本地直连模型）
│   ├── inference/              # 第三阶段：Web 后端复用的推理模块（YOLO / VLM API / 并排图 / 流水线）
│   ├── api/                    # 第三阶段：FastAPI 后端（JWT 登录、SQLAlchemy 入库、RQ 任务队列、worker）
│   └── web/app.py              # 第三阶段：Gradio 前端（登录 / 上传 / 轮询 / 历史）
├── Dataset/                    # 训练数据（COCO 桌面 20 类子集，1677 图）
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   ├── data.yaml
│   └── stats.json
├── Model/                      # 模型权重
│   ├── best.pt                 # YOLOv8n 最佳权重
│   ├── last.pt                 # 最后一轮权重
│   └── yolov8n.pt              # 预训练骨干（训练起点）
├── Results/                    # 训练日志与曲线
│   ├── train_log.csv           # 每轮耗时 / 训练损失 / 验证损失 / 准确率(mAP)
│   ├── train_summary.json      # 训练总耗时、最佳指标
│   ├── curves/                 # loss_curves.png、accuracy_curves.png、epoch_time.png
│   ├── test_metrics.json       # 测试集独立评估结果
│   ├── test_per_class.csv      # 测试集逐类指标
│   ├── test_eval/              # 测试集评估图（PR 曲线、混淆矩阵等）
│   ├── train_yolov8n/          # Ultralytics 训练产物（results.png 等）
│   └── predict/                # test.py 输出的框图 + json
├── Compare/                    # 双方案对比结果（验证集 167 张）
│   ├── per_image/<图名>.json   # 单图记录：GT / YOLO / VLM 三方计数 + VLM 原始输出
│   ├── per_image/<图名>.jpg    # 左右并排对比图（左 YOLO 框图，右 VLM 结果面板）
│   ├── summary.csv             # 每图一行指标
│   ├── summary.json            # 总体指标
│   └── report.md               # 对比报告（Markdown 表格 + 结论）
├── docs/                       # 文档
│   ├── README.md               # 本文件
│   ├── CHANGELOG.md            # 更新记录
│   ├── 01-考核要求解读与环境选型指南.md
│   ├── 02-训练操作手册.md
│   └── 03-方案二对比实验.md
├── env/                        # 环境配置
│   ├── environment.yml
│   └── requirements.txt
├── prompts/                    # VLM 提示词
│   ├── count_items_coco.txt    # 评测版（场景无关）
│   └── count_items.txt         # 真实桌面版（仅桌面物品）
├── Deploy/                     # 第三阶段部署（Docker Compose）
│   ├── docker-compose.yml      # nginx + web + api + worker + redis 五服务
│   ├── docker-compose.codespace.yml  # Z3 覆盖文件：加 ollama 本地 VLM 服务（无需 API Key）
│   ├── docker-compose.wsl.yml  # 方案 A 覆盖文件：VLM 指向 Windows 本地 Qwen3-VL（18080）+ 清华源 + 8080
│   ├── setup_wsl.sh / start_wsl.sh / start_vlm_windows.ps1  # 方案 A：一键准备 / 一键启动 / Windows 侧 VLM 启动
│   ├── wsl.env.example         # 方案 A 环境模板（VLM=qwen3-vl-2b-local，无 Key）
│   ├── Dockerfile.api          # API/Worker 镜像（torch CPU + ultralytics + fastapi…）
│   ├── Dockerfile.web          # Gradio 前端镜像
│   ├── nginx.conf              # 反向代理 + 静态资源（/media、/samples）
│   ├── requirements-api.txt / requirements-web.txt
│   ├── .env.example            # Z1 模板：复制为 .env 后填 VLM_API_KEY / SECRET_KEY
│   └── codespace.env.example   # Z3 模板：VLM 指向本地 Ollama，无需 Key
├── .devcontainer/              # Z3：GitHub Codespaces 一键环境（devcontainer + setup.sh + start.sh）
├── Report/                     # 本地提交材料（不入库）：Word 版报告/介绍、生成脚本、图表、预览
├── .gitignore                  # 根目录必需文件：git 忽略规则
└── .dockerignore               # 根目录必需文件：Docker 构建上下文排除（只送 Code/ + prompts/）
```

## 2. 环境

RTX 50 系（Blackwell / sm_120）**必须**用 cu128 或更新的 PyTorch 轮子：

```powershell
conda create -n desk-yolo python=3.11 -y
conda activate desk-yolo
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r env/requirements.txt

# 方案二（VLM）额外依赖
pip install "transformers>=4.57" accelerate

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

# ④ 方案二 + 对比：先下载视觉大模型（4.3GB，只需一次），再跑整个验证集
python Code/compare.py --download-only
python Code/compare.py --split val          # 约 8 分钟 → Compare/report.md

# ⑤ 打开网页版双方案并排对比（推荐答辩演示）
python Code/app.py                          # 浏览器打开 http://127.0.0.1:7860
```

## 4. 数据集

- 来源：**COCO 2017 val2017**（官方下载，约 778MB 图片 + 241MB 标注），筛选出
  **COCO 桌面 20 类子集**，再按 `8:1:1` 划分 train / val / test（随机种子 42，可复现）。
- 实际规模（已生成）：**1677 张图 / 7104 个标注实例**
  - train 1341 张（5667 实例）· val 167 张（744 实例）· test 169 张（693 实例）
- 类别：`cup, bottle, wine glass, bowl, fork, knife, spoon, laptop, mouse, keyboard,
  cell phone, book, clock, scissors, vase, potted plant, remote, tv, toothbrush, hair drier`
- 只保留「含目标类别」的图片，标注转成 YOLO 归一化格式（`class cx cy w h`），
  标签文件名与图片名严格一致。
- ⚠️ **长尾提示**：`book 1129 / bottle 1013 / cup 895` 实例最多，而
  `toothbrush 57 / scissors 36 / hair drier 11` 实例极少，这几类的 mAP 会接近 0，
  写报告时当作「长尾类别分析」即可。
- 想换类别：`python Code/prepare_dataset.py --classes cup,bottle,bowl,book,laptop,... --ratio 0.7 0.15 0.15`
- 下载走系统代理很慢时脚本已默认**强制直连**；需要代理请加 `--proxy http://127.0.0.1:7890`

## 5. 训练日志说明

`Results/train_log.csv` 每轮一行：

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

## 7. 方案二：视觉大模型对比（Code/compare.py）

```powershell
python Code/compare.py --download-only          # 下载 Qwen3-VL-2B（4.3GB，走 hf-mirror，只需一次）
python Code/compare.py --source 图片路径        # 单图对比
python Code/compare.py --split val              # 整个验证集（167 张，约 8 分钟）
python Code/compare.py --split test --limit 20  # 先跑 20 张试水
```

每张图依次走两条链路再对比：

1. **YOLO**：`Model/best.pt` 检测 → 按类计数（毫秒级）
2. **VLM**：Qwen3-VL-2B 本地推理 → 按提示词输出 JSON 物品清单 → 按类计数（约 2~4 秒）
3. **对比**：两边各自与人工标注（GT）比较 + 互相比较，输出 F1 / 计数 MAE / 逐图完全答对率 / 耗时

产物：`Compare/report.md`、`Compare/summary.csv`、`Compare/summary.json`、
`Compare/per_image/<图名>.jpg`（左右并排对比图）。实测结论见
[`03-方案二对比实验.md`](03-方案二对比实验.md)。

> 提示：默认用评测版提示词 `prompts/count_items_coco.txt`（场景无关，适配 COCO 验证集）；
> 拍真实桌面照片时换成 `prompts/count_items.txt`（限定桌面场景）。

## 8. 网页版演示（Code/app.py）

```powershell
python Code/app.py                    # 打开 http://127.0.0.1:7860
python Code/app.py --port 7861        # 换端口
python Code/app.py --no-vlm           # 只跑 YOLO，不加载 VLM
```

页面里：**上传图片**（或点示例）→ 左边是 YOLO 检测框图，右边是 VLM 清点面板，
下方是逐类计数对照表（GT / YOLO / VLM）、耗时、VLM 原始输出。
图片来自 `Dataset/` 时自动显示人工标注 GT。

## 9. 仓库里什么进 git（.gitignore 说明）

**入库**：`Code/` 源码、`Dataset/` 数据、`Model/` 权重、`Results/` 训练产物与曲线、
`Compare/` 对比结果、`docs/` 文档、`env/` 环境、`prompts/` 提示词、`Deploy/` 部署配置（`.env.example`，不含真实 `.env`）。

**忽略**：`.cache/`（4.3GB 的 VLM 权重等运行时缓存）、`.tmp/`、`.idea/`、`__pycache__/`、
`.venv/`、`*.mp4`（视频素材）、`.env`（密钥）、`Report/`（本地 Word 报告与项目介绍）、`Deploy/data/`（三阶段运行数据）。
**不屏蔽任何项目成果文件夹**：`Results/` 下权重副本、`Compare/app/` 临时对比图、`Dataset/labels/*.cache` 也一并入库。

> `.gitignore` 与 `.dockerignore` 是根目录仅有的两个文件——git / Docker 规则要求必须在仓库根（不能放进子文件夹）。
> `.dockerignore` 让 Docker 构建上下文只包含 `Code/` 与 `prompts/`，数据/权重运行时只读挂载，不进镜像。

## 10. 第三阶段：Web 应用 + Linux/Docker 部署

把第二阶段项目改造成「FastAPI + SQLAlchemy + JWT + Redis/RQ + Gradio + nginx」的 Web 应用，Docker Compose 部署到 Linux 云服务器；
YOLO 在服务器 CPU 本地推理，VLM 走免费 API（智谱 GLM-4V-Flash 等）。**完整说明见 [`04-第三阶段方案与部署说明.md`](04-第三阶段方案与部署说明.md)。**

```powershell
# 本地开发（Windows，无需 Docker；无 API Key 时可用 Report/_stage3_test/mock_vlm.py 联调）
conda activate desk-yolo
$env:VLM_API_KEY="你的key"; $env:QUEUE_MODE="eager"
python -m uvicorn Code.api.main:app --host 127.0.0.1 --port 8000     # 终端 1：后端 + /api/docs
$env:API_BASE="http://127.0.0.1:8000"; $env:PORT="7860"; python -m Code.web.app   # 终端 2：前端
```

```bash
# 云服务器部署（Ubuntu + Docker，Z1 零成本方案）
cd /opt && git clone https://github.com/KJGBSJ123/YOLOvsMODEL.git yolo-vs-model && cd yolo-vs-model
cp Deploy/.env.example Deploy/.env     # 填 VLM_API_KEY / SECRET_KEY
mkdir -p Deploy/data/results
cd Deploy && docker compose up -d --build     # 5 个服务：nginx / web / api / worker / redis
# 浏览器打开 http://<服务器IP>/ ，演示账号 demo / demo123456
```

| 服务 | 镜像 | 作用 |
|---|---|---|
| `nginx` | nginx:1.27-alpine | 80 入口：`/api/`→api、`/`→web、`/media/`→结果图（静态）、`/samples/`→示例图（静态） |
| `api` | Dockerfile.api | FastAPI：JWT 登录、任务校验、入队、查询；`/api/docs` Swagger |
| `worker` | Dockerfile.api | RQ 消费者：跑 YOLOv8（CPU）+ 调 VLM API → 写结果与并排图 |
| `web` | Dockerfile.web | Gradio 前端：登录 / 上传 / 选示例 / 轮询 / 并排展示 / 历史 |
| `redis` | redis:7-alpine | 消息队列（RQ 后端） |

> **不想申请云服务器 / 不想注册 API Key？** 走 **Z3 零申请路线**：GitHub Codespaces（Linux + Docker，免费额度）+ 本地 Ollama 视觉大模型
> （`qwen3-vl:2b-instruct`，约 1.9GB，CPU 推理）。操作只有：`git push` → 建 Codespace → 终端 `bash .devcontainer/start.sh` → 打开 80 端口地址。
> 详见 [`05-第三阶段-Codespaces零申请部署.md`](05-第三阶段-Codespaces零申请部署.md)。
>
> **Codespaces 在你的网络下创建/连接不稳定？** 用 **本机一键直跑**：`conda activate desk-yolo` 后
> `python Code/local_start.py`，自动起「本地 Qwen3-VL-2B（GPU）+ FastAPI + Gradio」三个服务，浏览器打开 `http://127.0.0.1:7860`，
> 登录 `demo / demo123456` 即可看完整 Web 流程（无需 Docker / 云服务器 / API Key）。详见
> [`06-第三阶段-本机Windows直跑.md`](06-第三阶段-本机Windows直跑.md)。
>
> **要把它真正部署到 Linux + Docker（考核「部署服务器」那条）**：走 **方案 A：本机 WSL2 + Docker**（0 元、不申请）——
> ① 管理员 PowerShell 放行 18080 防火墙；② Windows 的 Anaconda Prompt 里 `python Code\local_vlm_server.py --host 0.0.0.0 --port 18080`（保持开着）；
> ③ WSL Ubuntu 里 `cd /mnt/c/Users/Lenovo/Desktop/YOLOvsMODEL && bash Deploy/setup_wsl.sh` → 浏览器 `http://localhost/`（登录 `demo / demo123456`）。
> 5 个容器（nginx/web/api/worker/redis）跑在 WSL 的 Docker 里，VLM 用 Windows 上本地 Qwen3-VL（GPU）。详见 [`07-第三阶段-WSL2-Docker部署.md`](07-第三阶段-WSL2-Docker部署.md)。

## 11. 参考

- 考核要求解读与环境选型：[`01-考核要求解读与环境选型指南.md`](01-考核要求解读与环境选型指南.md)
- 训练操作手册（含实测结果）：[`02-训练操作手册.md`](02-训练操作手册.md)
- 方案二对比实验（含结论）：[`03-方案二对比实验.md`](03-方案二对比实验.md)
- 第三阶段部署（云服务器 + 免费 API 的 Z1 零成本路线）：[`04-第三阶段方案与部署说明.md`](04-第三阶段方案与部署说明.md)
- 第三阶段零申请部署（GitHub Codespaces + 本地 Ollama，Z3）：[`05-第三阶段-Codespaces零申请部署.md`](05-第三阶段-Codespaces零申请部署.md)
- 第三阶段本机直跑（无 Docker，`python Code/local_start.py`）：[`06-第三阶段-本机Windows直跑.md`](06-第三阶段-本机Windows直跑.md)
- 第三阶段方案 A：本机 WSL2 + Docker 部署（VLM 用 Windows 本地 Qwen3-VL）：[`07-第三阶段-WSL2-Docker部署.md`](07-第三阶段-WSL2-Docker部署.md)
- 更新记录：[`CHANGELOG.md`](CHANGELOG.md)
- Ultralytics YOLOv8 文档：<https://docs.ultralytics.com/models/yolov8/>
- COCO 数据集：<https://cocodataset.org>
- Qwen3-VL：<https://github.com/QwenLM/Qwen3-VL>
