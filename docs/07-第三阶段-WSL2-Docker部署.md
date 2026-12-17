# 第三阶段 · 方案 A：本机 WSL2 + Docker 部署（零申请、零费用）

> 目标：在**本机 WSL2 Ubuntu（真实 Linux）+ Docker Engine** 上跑起 **5 个容器**
> （nginx / web / api / worker / redis）；YOLO 在 worker 容器内 CPU 推理；
> **VLM 用 Windows 上的本地 Qwen3-VL-2B（RTX 5070 GPU，`Code/local_vlm_server.py`，端口 18080）**，
> 容器通过 WSL 网关 IP 访问它。**不需要云服务器、不需要注册 API Key、不需要 GitHub / 大镜像下载**。

## 0. 为什么这样设计（踩过的坑）

| 尝试 | 结果 |
|---|---|
| Docker Hub 直连拉 `python / nginx / redis` | 不通 → 已配 3 个镜像加速源（daocloud / 1ms / xuanyuan），小镜像 4 秒可拉 |
| WSL 里装 Ollama（官网 install.sh） | `ollama.com/install.sh` 会跳到 **github.com**，WSL 里 github 不通 → 失败 |
| Docker Hub 拉 `ollama/ollama` 大镜像 | 经加速源卡在 `Pulling fs layer`（5 分钟无进展）→ 放弃 |
| **VLM 用 Windows 本地 Qwen3-VL（已验证 GPU 3~5 秒/张）** | ✅ 不下载任何大文件、不依赖 GitHub、速度快 |

> 所以：**5 个容器都在 WSL 的 Docker 里；只有 VLM 推理跑在 Windows 宿主机（GPU）**，容器通过
> `http://<Windows主机IP>:18080/v1` 调用（OpenAI 兼容接口）。Windows 主机 IP 就是 WSL 的默认网关，`start_wsl.sh` 会自动算好并注入 compose。

## 1. 操作步骤（当前状态：WSL2 + Docker 已装好，直接从第 1 步开始）

### 第 1 步（Windows，管理员 PowerShell，只需一次）：放行防火墙 18080

开始菜单搜 **PowerShell** → 右键 **以管理员身份运行**：

```powershell
New-NetFirewallRule -DisplayName "YOLOvsMODEL LocalVLM 18080" -Direction Inbound -Protocol TCP -LocalPort 18080 -Action Allow
```

（不加这条，WSL 里的容器访问不到 Windows 上的 VLM 服务。）

### 第 2 步（Windows，Anaconda Prompt）：启动本地 VLM（**保持窗口开着**）

```powershell
conda activate desk-yolo
cd C:\Users\Lenovo\Desktop\YOLOvsMODEL
python Code\local_vlm_server.py --host 0.0.0.0 --port 18080
```

等它打印：

```
[vlm] Ready: http://0.0.0.0:18080/v1  （模型 qwen3-vl-2b-local；OpenAI 兼容；无需 API Key）
```

> 如果之前开的 `python Code\local_start.py`（本机直跑版）还在跑，先 Ctrl+C 停掉（它占着 18080）；
> 重启电脑后也要重新执行这一步（每次开机一次）。

### 第 3 步（WSL Ubuntu 终端）：一键准备 + 启动

```bash
cd /mnt/c/Users/Lenovo/Desktop/YOLOvsMODEL && bash Deploy/setup_wsl.sh
```

脚本会：同步最新 `Code/` 与 `Deploy/` 到 `~/YOLOvsMODEL` → 确认 Docker/Compose（已装，秒过）→ 确认镜像加速已生效 →
生成 `Deploy/.env` → **检查 Windows VLM 可达** → `docker compose -f docker-compose.yml -f docker-compose.wsl.yml up -d --build`
（拉 python/nginx/redis 小镜像 + 构建 api/worker、web 两个镜像，首次约 5~12 分钟）→ 等 `/api/health` → 校验 worker → Windows VLM 连通。

看到这段就成功了：

```
==================================================
 启动完成！Windows 浏览器打开： http://localhost/  （或 http://localhost:8080/）
 登录：demo / demo123456   示例图：000000366225.jpg / 000000465718.jpg
 说明：VLM = Windows 上的本地 Qwen3-VL（GPU，约 3~5 秒/张）；YOLO 在 worker 容器内 CPU 跑
==================================================
```

### 第 4 步：打开网页测试

Windows 浏览器打开 `http://localhost/`（不行就 `http://localhost:8080/`）→ 登录 `demo / demo123456` →
下拉选 `000000366225.jpg` → **🚀 开始对比**（约 5~10 秒）→ 并排图（YOLO 框 + VLM 面板）、GT/YOLO/VLM 对照表、VLM JSON、底部历史。
再选 `000000465718.jpg`：GT 7 / YOLO 7 / VLM 6。

## 2. 日常使用（重启电脑后）

```bash
# ① Windows 上开 VLM（Anaconda Prompt，保持窗口开着）
cd C:\Users\Lenovo\Desktop\YOLOvsMODEL && python Code\local_vlm_server.py --host 0.0.0.0 --port 18080
# ② WSL Ubuntu 终端里启动容器（10~30 秒）
cd ~/YOLOvsMODEL/Deploy && bash start_wsl.sh

# 改了 Windows 侧代码后（同步 + 重建）
cd /mnt/c/Users/Lenovo/Desktop/YOLOvsMODEL && bash Deploy/setup_wsl.sh

# 日常运维（在 ~/YOLOvsMODEL/Deploy）
dc() { docker compose -f docker-compose.yml -f docker-compose.wsl.yml "$@"; }
dc ps                       # 5 个容器状态
dc logs -f api worker       # 后端 / 任务日志
dc logs -f nginx            # 反向代理日志
dc restart api worker       # 重启
dc down                     # 停掉（数据保留在 data 卷）
curl -s http://localhost:8080/api/health
```

## 3. 架构（WSL2 版）

```
Windows 浏览器  http://localhost/          （WSL2 自动把 localhost 转发到 WSL）
        │
        ▼  :80 / :8080
   nginx（容器）  ── 反向代理 + 静态文件
   ├─ /api/     → api:8000    FastAPI（JWT / SQLAlchemy / 入队 / 查任务 / Swagger /api/docs）
   ├─ /media/   → /data/results  （并排图静态文件）
   ├─ /samples/ → Dataset/images/val（示例图静态）
   └─ /        → web:7860     Gradio 前端（登录/上传/轮询/并排展示/历史）
        │
   worker（容器）─ YOLOv8（CPU，Model/best.pt）
        └───────── VLM → http://<Windows主机IP>:18080/v1
                          = Windows 上的 Code/local_vlm_server.py（Qwen3-VL-2B + RTX 5070 GPU）
   redis（容器）─ RQ 消息队列：POST /api/compare 入队 → worker 消费 → 结果写库 → 前端轮询
   SQLite：/data/app.db（Deploy/data 卷，SQLite WAL）
```

**与云服务器版（`docs/04`）的差异**：只多了一个覆盖文件 `Deploy/docker-compose.wsl.yml`
（VLM 指向 Windows 本机 VLM 服务、pip 清华源、nginx 加 8080），代码一行没改。

## 4. 演示视频分镜（Linux + Docker 版，约 4 分钟）

| 时间 | 画面 | 口播要点 |
|---|---|---|
| 0:00–0:25 | WSL 终端：`uname -a`、`cat /etc/os-release \| head -2`、`docker --version`、`docker compose version` | 「这是 WSL2 里的 Ubuntu Linux 环境，Docker 与 Compose 已装好」 |
| 0:25–0:55 | `cd ~/YOLOvsMODEL/Deploy && docker compose -f docker-compose.yml -f docker-compose.wsl.yml ps` | 「五个容器：nginx 反向代理、Gradio 前端、FastAPI 后端、RQ worker、redis 消息队列；大模型是本机的 Qwen3-VL」 |
| 0:55–1:15 | `docker compose ... logs --tail 15 api worker`；切到 Windows 的 VLM 窗口看 `Ready` 日志 | 「API/worker 启动日志；VLM 是本地 Qwen3-VL-2B（GPU），不需要 API Key」 |
| 1:15–1:35 | 浏览器 `http://localhost/` → 登录 demo | 「JWT 登录；任务按用户隔离并写入 SQLite」 |
| 1:35–2:35 | 选 `000000366225.jpg` → 开始对比 | 「提交任务入队 → worker 异步处理（YOLO 容器内 CPU + 本地 VLM GPU）→ 页面轮询；左边 YOLO 框（3 个，漏手机）、右边 VLM 清单（4 件全对）、下方 GT/YOLO/VLM 对照表」 |
| 2:35–3:10 | 再选 `000000465718.jpg` | 「第二个案例：YOLO 总数 7 对、VLM 6 件漏一个键盘——两种方案互补」 |
| 3:10–3:35 | 底部历史记录；打开 `http://localhost:8080/api/docs` | 「结果写入 SQLite 可查历史；后端有 Swagger 接口文档」 |
| 3:35–4:00 | 回终端 `docker compose ... logs --tail 15 worker` | 「任务生产与消费、结果返回都能在日志里看到」 |

## 5. 排错

| 现象 | 处理 |
|---|---|
| `连不上 Windows 上的本地 VLM 服务` | ①管理员 PowerShell 跑防火墙规则（第 1 步）；②Windows 上启动 `python Code\local_vlm_server.py --host 0.0.0.0 --port 18080` 并等 `Ready`；③旧的 `local_start.py` 是否占着 18080 → Ctrl+C 停掉 |
| Windows 本机 `curl http://127.0.0.1:18080/health` 通，但 WSL 不通 | 防火墙规则没生效 / 被别的策略拦：`Get-NetFirewallRule -DisplayName "*LocalVLM*"` 查看；或 `ip route show default` 看网关 IP 是否变化（脚本会自动取，无需手改） |
| `docker pull` 超时/失败 | 确认 `docker info \| grep -A3 "Registry Mirrors"` 有 3 个源；没有就 `sudo systemctl restart docker`；仍是慢可重试（镜像层缓存） |
| `permission denied ... docker.sock` | 前面加 `sudo`，或重开 Ubuntu 终端（已加入 docker 组） |
| 构建镜像慢/卡在某一步 | 首次装 torch CPU（~200MB）+ ultralytics + gradio；`download.pytorch.org`/清华源在 WSL 实测可达；重跑会走缓存 |
| 浏览器 `http://localhost/` 打不开 | 试 `http://localhost:8080/`；WSL 里 `hostname -I` 取 IP 试 `http://<ip>/`；`dc ps` 看 nginx 是否 Up |
| 网页 502 | api/web 未就绪：`dc logs --tail 50 api web`；等 `curl http://localhost:8080/api/health` 返回 ok |
| 任务失败 `VLM 请求失败/超时` | 看 Windows VLM 窗口是否还在跑、是否被防火墙拦；`dc logs --tail 20 worker` |
| 任务一直「处理中」 | `dc logs --tail 30 worker`；`dc ps redis worker`；Windows VLM 是否 `Ready` |
| 重启电脑后网页打不开 | 先开 Windows VLM 窗口 → WSL 里 `bash start_wsl.sh` |
| 改 Windows 侧代码没生效 | 重新跑 `bash Deploy/setup_wsl.sh`（会同步 Code/Deploy 并 `--build`） |
| 改了 compose/Dockerfile 后 | `bash start_wsl.sh --build` |

## 6. 资源与成本

| 项 | 说明 |
|---|---|
| 费用 | **0 元**（WSL2、Docker、Python 包、本地 VLM 全部免费；无需账号/API Key） |
| 磁盘 | 镜像约 2~3GB（不含 ollama 大镜像）+ 数据；WSL 虚拟盘默认 1TB 上限，按需增长 |
| 内存 | 构建时约 3~4GB；运行时约 2~3GB（VLM 在 Windows 的 GPU 上） |
| 首次时间 | 约 5~12 分钟（构建镜像）；之后启动 10~30 秒 |
| 前提 | Windows 上 VLM 窗口保持运行（GPU 推理）；WSL2 + Docker 已装好 |

## 7. 验收对照（第三阶段）

| 要求 | WSL2 部署版对应 |
|---|---|
| 复用第二阶段项目 → Web 应用 | FastAPI + SQLAlchemy + JWT + Gradio（`Code/api`、`Code/web`、`Code/inference`） |
| 网页复现双方案对比 | `http://localhost/`：同图上并排 YOLO 框 + VLM 清单、GT/YOLO/VLM 对照表、VLM 原始 JSON、历史记录 |
| **Linux + Docker 部署服务器** | WSL2 Ubuntu + Docker Engine，`docker compose` 起 5 个容器（nginx/web/api/worker/redis）；`/api/health` 与真实对比任务验证页面、接口、模型全联通 |
| 演示网页运行与项目启动过程 | 第 4 节视频脚本（Linux 环境、Docker 版本、服务状态、日志、浏览器流程、VLM 窗口） |
| 学习点 | FastAPI ✓ SQLAlchemy ✓ Gradio ✓ Linux ✓ Docker/Compose/数据挂载 ✓ nginx ✓ JWT ✓ Redis+RQ 消息队列 ✓ |
| 仓库/文档/视频/创新 | 仓库小步提交；docs/04~07 + README；视频按第 4 节；本地 VLM 替代云端 API 属自主拓展 |
