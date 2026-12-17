# 第三阶段 · 本机 Windows 直跑（无 Docker / 无云服务器 / 无 API Key）

> 用途：Codespaces / 云服务器网络不顺时，**先在本机把 Web 版真正跑起来**（本地 Qwen3-VL-2B + GPU、
> YOLO、FastAPI + JWT + SQLAlchemy、Gradio 前端），验证流程、录演示视频。
> 缺的只有「Linux + Docker 部署」这一段画面 —— 详见文末「后续补齐」。

## 1. 一条命令启动

先激活环境（Anaconda Prompt / PowerShell 里 `conda activate desk-yolo`），在项目根目录：

```powershell
cd C:\Users\Lenovo\Desktop\YOLOvsMODEL
conda activate desk-yolo
python Code/local_start.py
```

脚本会自动依次启动并等待就绪（Ctrl+C 会一起停掉）：

| 服务 | 地址 | 说明 |
|---|---|---|
| 本地 VLM 服务 | `http://127.0.0.1:18080/v1` | `Code/local_vlm_server.py`：把本地 Qwen3-VL-2B（`.cache/Qwen3-VL-2B-Instruct`）包成 OpenAI 兼容接口，GPU 推理，**无需 API Key** |
| FastAPI 后端 | `http://127.0.0.1:8000` | JWT 登录、SQLAlchemy（SQLite 在 `Deploy/data/app.db`）、任务（eager 模式后台线程）、`/api/docs` |
| Gradio 前端 | `http://127.0.0.1:7860` | 自动打开浏览器；登录 → 上传/选示例 → 开始对比 → 并排结果 + 对照表 + VLM JSON + 历史 |

登录：**`demo / demo123456`**（或点「注册新账号」）。
示例图：`000000366225.jpg`（GT 4 / YOLO 3 漏手机 / VLM 4 全对）、`000000465718.jpg`（GT 7 / YOLO 7 / VLM 6）。

**结果图怎么显示**：并排对比图用 Gradio 原生 `gr.Image` 组件显示 —— 前端从后端 `GET /media/<文件>` 取图片字节，
转成 PIL.Image 交给组件（Gradio 自己提供文件服务，支持全屏/下载）。**不依赖 nginx、不拼 HTML**；
翻页/重启后需要重新点一次「开始对比」，图文件本身一直保存在 `Deploy/data/results/`。

> 重跑提示：新脚本检测到端口被**上次残留的 python 进程**占用时，会自动结束它再启动；若被其他程序占用则报错提示换端口。

可选参数：`--no-open`（不自动开浏览器）、`--web-port 7861`、`--api-port 8001`、`--vlm-port 18081`、`--device cpu`（没 GPU 时用，很慢）。

## 2. 实测结果（2026-12-17，RTX 5070 8GB，本机真实模型）

- 启动：VLM 加载约 10~20 秒；三个服务全部就绪约 30 秒内
- 示例 `000000366225.jpg` 对比任务：**总耗时约 12 秒**（YOLO 首帧含初始化 3.4s + 本地 Qwen3-VL 3.9s）
  - GT：`tv 1 / cell phone 1 / mouse 1 / keyboard 1`（4 件）
  - YOLO：`tv 1 / mouse 1 / keyboard 1`（3 件，漏了手机）
  - VLM（本地）：`mouse 1 / keyboard 1 / tv 1 / cell phone 1`（4 件全对，JSON 可解析）
- 端到端测试（`Report/_stage3_test/test_local.py`）：**13 / 13 通过** —— VLM 健康、API 健康、Gradio 200、demo 登录、
  提交任务、任务完成、VLM 成功且可解析、GT 读取、YOLO 检测、并排图生成、结果图下载、历史记录

## 3. 和「完整版（Docker 部署）」的差异

| 项 | 本机直跑 | 完整版（`docs/04` Z1 / `docs/05` Z3） |
|---|---|---|
| 进程 | 3 个本机进程（VLM / API / Gradio） | 6 个容器：nginx / web / api / worker / redis / ollama |
| 队列 | `QUEUE_MODE=eager`（后台线程，接口一致） | Redis + RQ（真消息队列） |
| 反向代理 | 无（浏览器直接访问 Gradio；结果图由 FastAPI `/media` 提供） | nginx：`/api/`、`/`、`/media/`、`/samples/` |
| 运行环境 | Windows + conda | Linux（Ubuntu / Codespaces）+ Docker Compose |
| 大模型 | 本地 Qwen3-VL-2B（GPU） | Z1：免费 API；Z3：本地 Ollama |

## 4. 演示视频分镜（本机直跑版，约 3 分钟）

| 时间 | 画面 | 口播要点 |
|---|---|---|
| 0:00–0:30 | 终端 `python Code/local_start.py` → 3 个服务就绪日志 | 「一条命令启动三个服务：本地视觉大模型服务、FastAPI 后端、Gradio 前端；VLM 用本地 Qwen3-VL-2B，不需要 API Key」 |
| 0:30–0:50 | 浏览器 `http://127.0.0.1:7860` → 登录 `demo / demo123456` | 「JWT 登录，任务按用户隔离，结果写入 SQLite」 |
| 0:50–1:50 | 选 `000000366225.jpg` → 开始对比（首次约 12 秒） | 「同一张图：左边 YOLO 检测框（3 个，漏手机），右边 VLM 清单（4 件全对），下方 GT/YOLO/VLM 对照表；任务异步执行，页面轮询」 |
| 1:50–2:20 | 再选 `000000465718.jpg` | 「第二张：YOLO 总数 7 对、VLM 6 件漏一个键盘——两种方案互补」 |
| 2:20–2:40 | 右侧历史记录；打开 `http://127.0.0.1:8000/api/docs` | 「结果入库可查历史；后端有 Swagger 文档」 |
| 2:40–3:00 | 可选：`Deploy/data/results/` 里的并排图；`Deploy/data/app.db` | 「结果图和数据库都在本地，可复查」 |

## 5. 后续补齐「Linux + Docker」两条路（代码不用改）

1. **本机 WSL2 + Docker Desktop**：管理员 PowerShell `wsl --install -d Ubuntu-22.04` → 重启 → 装 Docker Desktop（WSL2 后端）→
   在 WSL 里克隆仓库，用 `Deploy/docker-compose.yml` + `Deploy/codespace.env.example`（VLM 指向本地 Ollama，或接本机 VLM 服务）；
2. **云服务器（Z1）**：按 [`04-第三阶段方案与部署说明.md`](04-第三阶段方案与部署说明.md) 领免费试用轻量服务器 + 免费 API Key，
   在服务器上 `docker compose up -d --build`（VLM 走 API，不需要 GPU）。

两条路都复用本仓库已有的 `Deploy/` 与 `Code/`，只是把「VLM 从哪来」换个配置。

## 6. 排错

| 现象 | 处理 |
|---|---|
| 结果图不显示 | 先确认跑的是最新代码：旧实例（旧前端）会把图片地址写成 `/media/...` 在 7860 上 404。重新运行 `python Code/local_start.py`（会自动结束占用端口的旧 python 进程），浏览器 F5 后再点一次「开始对比」；图文件在 `Deploy/data/results/` |
| 提示端口被占用 | 脚本已自动清理残留 python；若被别的程序占用，换端口：`python Code/local_start.py --web-port 7861` |
| 卡在「加载本地 Qwen3-VL-2B」 | 首次加载约 10~20 秒；超过 60 秒看上面是否有报错 |
| 报 `triton` / `liger-kernels` | 已内置 `USE_HUB_KERNELS=NO`（`local_vlm_server.py` 顶部），若手动跑 compare 也需设这个环境变量 |
| 没 GPU / 显存不足 | `python Code/local_start.py --device cpu`（会慢很多，约 30~90 秒/张） |
| 浏览器没自动打开 | 手动访问 `http://127.0.0.1:7860` |
| 上传图片报 413 | 本机无 nginx；上限由 `MAX_UPLOAD_MB`（默认 20MB）控制 |
| 想重置数据 | 删除 `Deploy/data/` 后重启（会重新建库并创建 demo 账号） |
