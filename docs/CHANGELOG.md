# 更新记录（CHANGELOG）

本项目遵循「按功能/按实验小步提交」，每完成一个可验证的里程碑就记录一条。
格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

---

## [v0.6.1] - 2026-12-17 —— 方案 A 修正：VLM 改用 Windows 本地 Qwen3-VL（GitHub / 大镜像不可用）

**问题**：WSL 里 `github.com` 不通 → Ollama 官网 `install.sh`（会跳 GitHub 下载安装包）失败；Docker Hub 大镜像 `ollama/ollama`
经加速源拉取卡在 `Pulling fs layer`；Ollama 安装包还缺 `zstd`（已加进 apt 列表）。

**改法**：WSL 里只跑 5 个容器（nginx / web / api / worker / redis，镜像都是小体积，加速源 4 秒可拉）；
**VLM 复用 Windows 上已跑通的 `Code/local_vlm_server.py`**（Qwen3-VL-2B + RTX 5070 GPU，OpenAI 兼容，端口 18080），
容器通过 `http://<Windows主机IP>:18080/v1` 调用（Windows 主机 IP = WSL 默认网关，`start_wsl.sh` 自动计算并注入 compose）。

### 改动

| 文件 | 说明 |
|---|---|
| `Deploy/docker-compose.wsl.yml` | 去掉 ollama 服务；api/worker `VLM_BASE_URL=http://${WINDOWS_HOST_IP:-127.0.0.1}:18080/v1`、`VLM_MODEL=qwen3-vl-2b-local`、`VLM_API_KEY=local`、`VLM_TIMEOUT=240`、`VLM_MAX_TOKENS=512`；build 用清华源；nginx 加 8080；web `POLL_TIMEOUT=300` |
| `Deploy/wsl.env.example` | 默认值改为本地 VLM（`VLM_MODEL=qwen3-vl-2b-local`） |
| `Deploy/start_wsl.sh` | 启动前：算 `WINDOWS_HOST_IP`（WSL 默认网关）→ `curl http://$IP:18080/health` 检查 Windows VLM，连不上就打印防火墙命令 + 启动命令并退出；compose up；等 `/api/health`；校验 `worker → Windows VLM` 连通；打印地址与提醒 |
| `Deploy/setup_wsl.sh` | 去掉 Ollama 安装/拉模型；改为：同步 Code/Deploy（含覆盖文件与脚本）→ apt（含 zstd）→ 镜像加速 + **重启 docker 让镜像源生效** → 生成 `.env` → 调 `start_wsl.sh --build` |
| `Deploy/start_vlm_windows.ps1` | Windows 侧启动本地 VLM 的小脚本（`python Code\local_vlm_server.py --host 0.0.0.0 --port 18080`） |
| `docs/07-第三阶段-WSL2-Docker部署.md` | 重写：前置（管理员 PowerShell 放行 18080 防火墙 + Windows 启动 VLM）→ WSL 跑 setup → `http://localhost/`；架构（5 容器 + Windows 上的 VLM GPU）；视频分镜、排错、验收 |

### 在用户 WSL 里的排查/验证

- WSL 已装好：Ubuntu 24.04.5、Docker 29.1.3（docker.io + compose 插件）、用户在 docker 组；`~/YOLOvsMODEL` 已复制
- 发现并修复：Docker 启动早于 `daemon.json` 写入 → 镜像源未生效；`systemctl restart docker` 后 `docker info` 显示 3 个 Registry Mirrors，`hello-world` 4 秒拉下
- 验证：WSL → Windows 主机（172.30.160.1）默认被 Windows 防火墙拦截（6 秒超时）→ 需要一次管理员规则（已写入操作步骤）

---

## [v0.6.0] - 2026-12-17 —— 第三阶段方案 A：本机 WSL2 + Docker 部署（Linux + Docker + 本地 Ollama）

补齐第三阶段「用 Linux + Docker 部署服务器」：WSL2 Ubuntu + Docker Engine 跑 5 个容器，VLM 用 WSL 里的 Ollama。

### 新增

| 位置 | 说明 |
|---|---|
| `Deploy/docker-compose.wsl.yml` | 方案 A 覆盖文件：api/worker 的 `VLM_BASE_URL=http://host.docker.internal:11434/v1` + `extra_hosts: host.docker.internal:host-gateway`；构建用清华 PyPI 源；nginx 加 8080；`POLL_TIMEOUT=300`；`VLM_TIMEOUT=240`/`VLM_MAX_TOKENS=1024`（不再起 ollama 容器，用 WSL 宿主机的 Ollama） |
| `Deploy/wsl.env.example` | 方案 A 环境模板：`SECRET_KEY=change-me`（脚本替换随机值）、`VLM_BASE_URL=http://host.docker.internal:11434/v1`、`VLM_MODEL=qwen3-vl:2b-instruct`、`PIP_INDEX` 清华源 |
| `Deploy/setup_wsl.sh` | **一键准备**（WSL 里跑一次）：① 复制仓库到 `~/YOLOvsMODEL`（排除 4.3GB `.cache`/Report/旧数据）② apt 换清华源装 `docker.io`+`docker-compose-v2` ③ 写 `/etc/docker/daemon.json` 镜像加速（daocloud/1ms/xuanyuan）并启动 Docker ④ 装 Ollama + 配 `OLLAMA_HOST/KEEP_ALIVE/CONTEXT_LENGTH`（无 systemd 时手动 `ollama serve` 兜底）⑤ 拉 `qwen3-vl:2b-instruct` ⑥ 生成 `.env` ⑦ 调 `start_wsl.sh --build` |
| `Deploy/start_wsl.sh` | **一键启动/恢复**：确保 Docker + Ollama + 模型 → `docker compose -f docker-compose.yml -f docker-compose.wsl.yml up -d [--build]` → 等 `/api/health` → 校验 `worker -> Ollama` 连通 → 打印 `http://localhost/` 与常用命令 |
| `docs/07-第三阶段-WSL2-Docker部署.md` | 3 步操作（管理员 PowerShell `wsl --install -d Ubuntu-24.04` → 重启 → Ubuntu 里 `bash Deploy/setup_wsl.sh` → `http://localhost/`）、架构图、日常命令、**演示视频分镜（Linux+Docker 版）**、排错表、资源与成本、验收对照 |

### 前期探测（决定配置的依据）

- 网络：`registry-1.docker.io` / `auth.docker.io` **不通** → 脚本配置 3 个 Docker Hub 镜像加速；`ghcr.io`、`mcr.microsoft.com`、`ollama.com`、`registry.ollama.ai`、`download.pytorch.org`、清华/阿里镜像站均可达
- 虚拟化：AMD Ryzen 9 8945HX，`VirtualizationFirmwareEnabled=True`，系统检测到 hypervisor → WSL2 可行
- 配置校验：三个 compose 文件 YAML 可解析（base 5 服务 / wsl 覆盖 4 服务 / codespace 覆盖 5 服务）；两个 `.sh` 为 LF 换行、无 CRLF

### 未实测（需用户按 docs/07 执行）

- WSL2 安装、`setup_wsl.sh` 实际运行、Docker 镜像拉取（镜像加速是否生效）、Ollama 在 WSL 里 GPU/CPU 推理速度
- 若某步失败：按 `docs/07` 第 7 节排错表处理，或把报错发我

---

## [v0.5.4] - 2026-12-17 —— 结果图显示重做（原生 gr.Image 组件）+ 旧进程清理 + 真实浏览器验证

**背景**：v0.5.3 之后用户仍看不到结果图。排查出两个原因：
1. 机器上一直跑着 15:06 启动的**旧实例**（占着 7860/8000/18080），之后所有重启都因端口被占失败 → 浏览器看到的还是旧前端（`/media/...` 相对地址在 7860 上 404）；
2. 新前端本身还有一个 Gradio 6 兼容错误：`gr.Image(show_download_button=...)` 参数不存在 → 新前端起不来。

### 改动

- **`Code/web/app.py` 重写前端结果展示**：不再用 `gr.HTML` 拼 `<img>`，改为前端 `GET {API_BASE}/media/<文件>` 取图片字节 → `PIL.Image` → 交给 **Gradio 原生 `gr.Image` 组件**（由 Gradio 自己提供文件服务，支持全屏/下载；不依赖 nginx/相对路径/浏览器差异）；
  同时修 Gradio 6 参数（去掉 `show_download_button`/`show_fullscreen_button`，`theme` 移到 `launch()`）；历史记录改到整行全宽显示（之前挤在右栏竖排）。
- **`Code/local_start.py`**：启动前若端口被占用，自动识别并结束**残留的 python 进程**（`netstat -ano` → `tasklist` → `taskkill /T /F`）；非 python 进程才报错提示换端口。
- **`docs/06`**：补充结果图显示方式、旧实例/结果图不显示排错。

### 实测（真实浏览器：Playwright + 系统 Edge 无头）

- `Report/_stage3_test/test_browser.py` 驱动 Edge：打开 `http://127.0.0.1:7860` → 登录 `demo/demo123456` → 上传 `000000366225.jpg` → 点「开始对比」→
  页面出现 `1824×1064` 的已加载图片（`gradio_api/file=...`，即并排对比图：左 YOLO 框 / 右 VLM 面板）→ **4/4 通过**，截图 `Report/_stage3_test/browser_result.png`
- 页面同时显示：逐类计数对照表（cell phone 1/0/1 ⚠️、keyboard 1/1/1、mouse 1/1/1、tv 1/1/1、合计 4/3/4）、运行信息（YOLO 3216ms、VLM 3772ms、总 10391ms）、VLM 原始 JSON、历史记录 8 条
- 已结束用户机上 15:06 残留的旧实例（PID 53708 / 38640 / 37916），端口已释放

---

## [v0.5.3] - 2026-12-17 —— 修复本机直跑时结果图不显示

- 原因：`Code/web/app.py` 把结果图写成相对地址 `/media/<文件>`，只有 Docker+nginx 部署时 nginx 才提供 `/media/`；
  本机直跑时页面在 `:7860`，没有 `/media` 路由 → 图 404（Docker 版不受影响）。
- 修复：`_render_html` 改用 `_media_base()` —— 显式 `MEDIA_BASE` 优先；本机直跑（API_BASE 为 `http://127.0.0.1:...`）时
  自动指向 API 的 `/media/`；Docker/nginx 模式仍返回相对 `/media/`。
- `Code/local_start.py`：给前端注入 `MEDIA_BASE=http://127.0.0.1:<api-port>`。
- 验证（`Report/_stage3_test/test_image_fix.py`，6/6 通过）：HTML `<img src>` 为 `http://127.0.0.1:8000/media/<id>_side.jpg`，
  该 URL 200 且 `image/jpeg`；Docker 模式下 `_media_base()` 仍为 `''`。
- 使用注意：改完要 **Ctrl+C 重启 `python Code/local_start.py`** 再点「开始对比」才会显示图。

---

## [v0.5.2] - 2026-12-17 —— 第三阶段：本机一键直跑 Web 版（无 Docker / 无云服务器 / 无 API Key）

Codespaces 创建/连接不稳定时的兜底路线：一条命令在本机起「本地 Qwen3-VL-2B（GPU）+ FastAPI + Gradio」，
完整 Web 流程（登录 → 上传/示例 → 异步对比 → 并排结果 + 对照表 + VLM JSON → 历史）都能真跑。

### 新增

| 位置 | 说明 |
|---|---|
| `Code/local_vlm_server.py` | 本地 VLM 小服务（OpenAI 兼容 `/v1/chat/completions`、`/v1/models`、`/health`）：复用第二阶段已下载的 Qwen3-VL-2B 与 `compare.VLMClient`（GPU 推理），无需 API Key；内置 `USE_HUB_KERNELS=NO` 避免 triton 报错 |
| `Code/local_start.py` | 一键启动：自动设好环境变量 → 起本地 VLM（18080）→ FastAPI（8000）→ Gradio（7860）→ 等全部就绪 → 自动开浏览器；Ctrl+C 级联退出；端口占用检查；支持 `--no-open/--web-port/--api-port/--vlm-port/--device` |
| `docs/06-第三阶段-本机Windows直跑.md` | 一条命令启动、实测结果、与完整版差异、演示视频分镜、后续补齐 Linux+Docker 两条路、排错 |

### 实测（本机，RTX 5070，真实模型）

- `python Code/local_start.py`：VLM 加载约 10~20s，三服务全部就绪；示例 `000000366225.jpg` 对比任务总耗时约 **12 秒**
  （YOLO 首帧含初始化 3.4s；本地 Qwen3-VL 3.9s）
- 结果：GT 4 件 / YOLO 3 件（漏手机）/ 本地 VLM 4 件全对（`mouse 1 / keyboard 1 / tv 1 / cell phone 1`，JSON 可解析）
- 端到端测试 `Report/_stage3_test/test_local.py`：**13/13 通过**（VLM 健康、API 健康、Gradio 200、demo 登录、
  提交任务、完成、VLM 输出可解析、GT 读取、YOLO 检测、并排图生成与下载、历史记录）
- 修复：本地 VLM 加载曾因 transformers 5.x 默认拉 hub kernels（liger-kernels 需 triton）而失败 → 设置 `USE_HUB_KERNELS=NO`
- 说明：本机版用 `QUEUE_MODE=eager`（后台线程）且无 nginx；「Linux + Docker 部署」一段仍需 WSL2+Docker 或云服务器补齐（docs/04、docs/05）

---

## [v0.5.1] - 2026-12-17 —— 第三阶段零申请部署：GitHub Codespaces + 本地 Ollama（Z3）

不想领云服务器、也不想注册 API Key 的路线：浏览器建 Codespace（Linux + Docker，免费额度），
本地 Ollama 跑 `qwen3-vl:2b-instruct`（约 1.9GB，CPU 推理），一条脚本启动整套服务。

### 新增

| 位置 | 说明 |
|---|---|
| `.devcontainer/devcontainer.json` | Codespaces 环境：universal 镜像 + docker-in-docker feature；4 核 16GB / 32GB；转发 80/8080/8000/11434；`postCreateCommand` 自动初始化 |
| `.devcontainer/setup.sh` | 初始化：生成 `Deploy/.env`（自动随机 `SECRET_KEY`、VLM 指向本地 Ollama）、建 `Deploy/data/results`、`chmod +x start.sh` |
| `.devcontainer/start.sh` | **一键启动**（幂等）：等 Docker → `docker compose -f docker-compose.yml -f docker-compose.codespace.yml up -d --build` → 等 Ollama → `ollama pull qwen3-vl:2b-instruct` → 等 `/api/health` → 尝试把 80 端口设 Public → 打印访问地址与账号 |
| `Deploy/docker-compose.codespace.yml` | Compose 覆盖文件：新增 `ollama` 服务；api/worker 的 `VLM_BASE_URL=http://ollama:11434/v1`（无需 Key）；`OLLAMA_CONTEXT_LENGTH=8192`；`VLM_TIMEOUT=240`/`VLM_MAX_TOKENS=1024`；`POLL_TIMEOUT=300`；`PIP_INDEX` 用 PyPI 官方源；nginx 额外映射 8080 |
| `Deploy/codespace.env.example` | Codespaces 环境模板（无任何 API Key） |
| `docs/05-第三阶段-Codespaces零申请部署.md` | 4 步操作、架构、免费额度与注意、详细步骤、演示视频分镜、与 Z1 切换关系、排错表、交付物清单 |

### 改动

- `Code/inference/vlm_api.py`：兼容本地 Ollama —— 无 `VLM_API_KEY` 也算已配置、无 Key 时不带 `Authorization` 头、
  响应 `content` 为空时回退 `reasoning_content`/`reasoning` 字段（思考型模型兜底）
- `docs/README.md` / `docs/04`：加入 Z3 入口与目录说明

### 实测（本机，无 Docker/Codespaces，只做接口级验证）

- `vlm_api` 对 Ollama 风格的 mock 服务 **10/10 通过**：对象形式 `image_url`（`data:image/jpeg;base64,...`，Ollama 源码确认支持）、
  无 Key 不带 Authorization、`reasoning` 兜底、404 返回错误字符串不抛异常、未配置时报错
- 配置文件校验：`docker-compose.yml` / `docker-compose.codespace.yml` YAML 可解析、服务名符合预期；`devcontainer.json` 合法 JSON
- **未验证**：Docker 构建、Codespaces 启动、Ollama 真实推理速度（本机无 Docker/WSL）——首次在 Codespaces 跑 `start.sh` 时留意日志

---

## [v0.5.0] - 2026-12-17 —— 第三阶段：Web 应用（FastAPI + JWT + RQ）+ Docker 部署

把第二阶段项目改造成可操作的 Web 应用并容器化部署（零成本 Z1：免费试用 Linux 服务器 + 免费 VLM API）。

### 新增

| 位置 | 说明 |
|---|---|
| `Code/inference/` | 从对比脚本抽出的推理模块：`common.py`（类别/JSON/GT/指标）、`yolo_engine.py`（YOLO 惰性加载，CPU/GPU 自动）、`vlm_api.py`（OpenAI 兼容多模态 API 客户端，失败不抛异常）、`render.py`（并排对比图，English 文案，Linux 免 CJK 字体）、`pipeline.py`（YOLO+VLM+GT+指标+存图） |
| `Code/api/` | **FastAPI 后端**：`main.py`（9 个接口 + Swagger `/api/docs`）、`db.py`（SQLAlchemy `User`/`Task` + SQLite WAL）、`auth.py`（PBKDF2 密码哈希 + HS256 JWT + 鉴权依赖 + 演示账号）、`tasks.py`（`solve_task` / `enqueue_task`）、`worker.py`（RQ worker 入口）、`config.py`（`.env` 配置） |
| `Code/web/app.py` | **Gradio 前端**：登录/注册 → 上传或选数据集示例 → 提交任务并轮询 → 并排对比图 + 逐类 GT/YOLO/VLM 表 + VLM 原始 JSON → 历史记录 |
| `Deploy/` | `docker-compose.yml`（nginx/web/api/worker/redis 五服务 + `./data` 卷 + redis 卷）、`Dockerfile.api`（torch CPU + ultralytics + fastapi）、`Dockerfile.web`（Gradio）、`nginx.conf`（`/api/`→api、`/`→web、`/media/`→结果图静态、`/samples/`→示例图静态）、`requirements-*.txt`、`.env.example` |
| `.dockerignore` | 构建上下文只送 `Code/` 与 `prompts/`；Dataset/Model/结果运行时只读挂载，不进镜像 |
| `docs/04-第三阶段方案与部署说明.md` | 学习点→实现对照、架构图与时序、接口清单与 curl、环境变量、免费 VLM API 申请、本地开发、**云服务器部署步骤**、演示视频脚本、验收对照、排错表、成本清单 |

### 实测（本机联调，mock VLM API 代替付费接口）

- 后端 25 项集成测试全部通过：健康检查、注册/登录/JWT 鉴权（无 token/伪造 token/错误密码 → 401）、示例列表、示例图与上传图对比任务、GT 读取（含上传图按原 stem 找标注）、越权隔离 404、历史记录、异常输入（400/422）、Swagger、结果图静态访问
- 前端：登录/注册、Generator 轮询、表格与 VLM 原始 JSON 渲染、历史刷新、未登录/未选图提示均正常；`http://127.0.0.1:17860` 返回 HTTP 200（32 个组件）
- 并排对比图渲染正常（YOLO 框 + VLM 面板；示例 `000000366225.jpg`：GT 4 / YOLO 3（漏手机）/ VLM 4）
- 本地 mock 联调脚本：`Report/_stage3_test/mock_vlm.py`、`test_api.py`（`Report/` 不入库）

### 设计说明

- 服务器侧 **VLM 走免费 API**（智谱 GLM-4V-Flash 等 OpenAI 兼容接口），YOLO 在 CPU 本地推理；第二阶段的本地 Qwen3-VL 版 `compare.py` / `app.py` 保留，可离线演示
- 队列支持 `QUEUE_MODE=rq`（线上，Redis + RQ）与 `eager`（本地无 Redis 时后台线程，接口一致）
- 待办：领免费试用云服务器、注册免费 VLM API Key → `docker compose up -d --build` → 录制第三阶段演示视频

---

## [v0.4.0] - 2026-12-14 —— Word 版项目报告与项目介绍（本地提交材料）

### 新增（位于 `Report/`，已加入 `.gitignore`，不上传仓库）

| 文件 | 说明 |
|---|---|
| `Report/项目报告.docx` | **详细版项目报告**（28 页）：封面、摘要、目录、10 章正文 + 第 11 章「个人感悟」留空（本人撰写）+ 3 个附录；含 14 张图（流程图、损失/准确率曲线、PR 曲线、混淆矩阵、并排对比案例等）与 20 张表（15 轮训练日志、测试集逐类指标、双方案逐类对比、问题与解决、验收对照等） |
| `Report/项目介绍.docx` | **简短版项目介绍**（2 页）：一句话定位、做了什么、核心结果表、如何运行、目录 |
| `Report/make_charts.py`、`Report/figs/` | 生成报告专用图表（总体对比、逐类 F1、总体流程图） |
| `Report/build_docs.py`、`Report/docx_helpers.py` | 用 python-docx 生成两份 Word 的脚本（可重新生成） |
| `Report/项目报告.pdf`、`Report/项目介绍.pdf` | 由 docx 转出的 PDF 预览 |

### 其他

- `.gitignore` 增加 `Report/`：Word 报告与介绍只做本地提交材料，不入库
- `docs/README.md`：目录结构加入 `Report/`，忽略清单同步更新
- 报告内容全部来自仓库真实数据（`Results/train_log.csv`、`test_metrics.json`、`Compare/summary.json` 等），重新运行 `python Report/build_docs.py` 可再生成

---

## [v0.3.0] - 2026-12-14 —— 网页版双方案对比页面 + 目录整理 + 上传策略调整

### 新增

| 文件 | 说明 |
|---|---|
| `Code/app.py` | **Gradio 双方案并排对比页面**：上传图片 → 左边 YOLO 检测框图，右边 VLM 清点面板，下方逐类计数对照表（GT/YOLO/VLM）、耗时、VLM 原始 JSON；支持置信度阈值、提示词切换、示例图片；图片来自 Dataset 时自动显示人工标注 GT |

### 整理

- **根目录只保留文件夹**：`README.md`、`CHANGELOG.md` 移入 `docs/`；`yolov8n.pt` 预训练骨干移入 `Model/`；
  `Model/Results/` 里被误移走的训练产物合并回根目录 `Results/`（代码路径恢复一致）
- `Code/model.py` 的 `build_model("yolov8n.pt")` 会优先使用 `Model/yolov8n.pt`，训练无需重新下载
- **入库**：源码、数据、权重、训练日志与曲线、对比结果（含 `Results/**/weights/`、`Compare/app/`、`Dataset/labels/*.cache`）；
  **仅忽略**：`.cache/`（4.3GB VLM 权重等运行时缓存）、`.tmp/`、`.idea/`、`__pycache__/`、`.venv/`、`*.mp4`、`.env`

### 修复 / 兼容

- `docs/README.md` 内所有相对链接按新目录调整；`docs/` 下的文档互相引用路径同步更新

### 实测

- `python Code/app.py` 启动后 `http://127.0.0.1:7860` 返回 HTTP 200；
  首图加载 YOLO+VLM 约 29 秒，之后每张约 7 秒（YOLO 0.02s + VLM 3~4s + 绘图）

---

## [v0.2.0] - 2026-12-14 —— 方案二：视觉大模型对比实验

用 **Qwen3-VL-2B-Instruct** 在本地实现视觉大模型方案，并在整个验证集（167 张）上与 YOLO 方案逐图对比。

### 新增

| 文件 | 说明 |
|---|---|
| `Code/compare.py` | 对比主脚本：① YOLO 检测计数 → ② Qwen3-VL 按提示词输出 JSON 物品清单计数 → ③ 与人工标注(GT)三方对比；产出并排对比图、逐图 JSON、CSV/JSON 汇总与 Markdown 报告；内置模型下载（hf-mirror 镜像 + 断点续传）、JSON 解析容错、类别名对齐、可选重试 |
| `prompts/count_items_coco.txt` | 评测版提示词：场景无关 + 紧凑 JSON（原来的「只统计桌面」版在 COCO 非桌面场景会全部答 0） |
| `03-方案二对比实验.md` | 选型理由、对比链路、指标口径、逐类结果、典型失败案例、适用场景与改进方向 |
| `Compare/`（不入库） | 167 组并排对比图 + 逐图 json + `report.md` / `summary.csv` / `summary.json` |

### 环境补充

- 安装 `transformers 5.27.1` + `accelerate 1.16.0`（方案二推理）
- 下载 `Qwen/Qwen3-VL-2B-Instruct`（4.25GB）到 `.cache/`（不入库）
- ⚠️ 必须设置 `USE_HUB_KERNELS=NO`，否则 transformers 5 会联网拉 `liger-kernels` 导致离线报错

### 实测结果（验证集 167 张 / 744 个人工标注实例）

| 指标 | YOLOv8n（方案一） | Qwen3-VL-2B（方案二） |
|---|---|---|
| 计数 Precision / Recall / F1 | 0.603 / 0.436 / 0.506 | **0.629 / 0.622 / 0.626** |
| 总数 MAE | 2.65 | **2.23** |
| 单图耗时（中位 / P90） | **24ms / 61ms** | 3563ms / 9057ms |
| 是否需要训练 | 需要（15 轮 + 标注） | **不需要（零样本）** |

- 两方案计数完全一致的图片仅 2.4%：错的地方不同，互补性强；
- 误差方向：YOLO 偏漏检（93 张少算），VLM 偏多算（93 张多算）；
- VLM JSON 可解析率 97.0%（5 张因目标过多、输出被截断而失败）。

### 已知问题

- VLM 输出长度受限：目标很多的图（>20 个）会截断 → 后续改为「只输出类别计数」或分块提问；
- 评测数据是 COCO 通用场景（含桥、街道等），不是真实桌面，需补拍桌面照片用 `prompts/count_items.txt` 再跑一轮；
- 单图均值耗时被 1 张机器休眠异常图（28 分钟）拉高，报告以中位数/P90 为准。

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
| `02-训练操作手册.md` | 从装 Miniconda、装 cu128 PyTorch 到训练、看结果、推理、排错的完整手册，含本机实测数据 |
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

- Gradio / FastAPI 双栏对比页面（同一张图，左右并排两套方案结果，可直接演示）
- 自采真实桌面照片（30~50 张）+ 用 `prompts/count_items.txt` 复跑对比，补充「真桌面」结论
- VLM 输出改造（只输出类别计数 / 分块提问）以解决复杂场景 JSON 截断
- 免费 API（智谱 GLM-4V-Flash / 百炼 / 硅基流动）同提示词横向对比，写进报告
- COCO train2017 扩充 / 半自动标注流程 / yolov8s 对比实验
