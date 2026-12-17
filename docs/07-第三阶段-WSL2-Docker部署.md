# 第三阶段 · 方案 A：本机 WSL2 + Docker 部署（零申请、零费用）

> 目标：在**本机 WSL2 Ubuntu（真实 Linux）+ Docker Engine** 上跑起完整五服务栈
> （nginx / web / api / worker / redis），YOLO 在容器内 CPU 推理，VLM 用 **WSL 里的 Ollama 本地模型**
> `qwen3-vl:2b-instruct`（约 1.9GB，GPU/CPU 自动），**不需要云服务器、不需要注册 API Key**。
>
> 操作只有 3 步：① 管理员 PowerShell 装 WSL2 → ② Ubuntu 里跑 `bash Deploy/setup_wsl.sh` → ③ 浏览器打开 `http://localhost/`。

## 0. 为什么是这条（前期探测结论）

- 本机：AMD Ryzen 9 8945HX、32 线程、RTX 5070 8GB、Virtualization 已开启 → WSL2 可行
- 网络：**Docker Hub（registry-1.docker.io）直连不通** → 脚本自动配置镜像加速（daocloud / 1ms / xuanyuan）；
  `ghcr.io`、`mcr.microsoft.com`、`ollama.com`、`registry.ollama.ai`、`download.pytorch.org`、清华 PyPI 均可达
- 之前失败的原因：Codespaces 创建/连接不稳（放弃）；本机直跑只覆盖 Windows，缺 Linux+Docker 画面

## 1. 第 1 步：安装 WSL2（Windows 端，管理员）

1. 开始菜单搜 **PowerShell** → 右键 **以管理员身份运行**
2. 执行：

```powershell
wsl --install -d Ubuntu-24.04
```

3. 等它下载安装完（几分钟），**重启电脑**
4. 重启后会自动/手动打开 Ubuntu 窗口（开始菜单里找 **Ubuntu 24.04**），首次启动让你设置 **用户名 + 密码**（记住密码，后面 `sudo` 要用）

> 如果 `wsl --install` 报错或卡住：
> - 先 `wsl --update --web-download` 再 `wsl --install -d Ubuntu-24.04 --web-download`
> - 或去 Microsoft Store 搜「Ubuntu 24.04」安装（如果 Store 能打开）
> - 确认 BIOS 里 CPU 虚拟化已开（本机检测已开）
> - 把报错发我，别硬扛

## 2. 第 2 步：在 Ubuntu 里跑一键脚本（只需一次）

打开 **Ubuntu 24.04** 终端，粘贴：

```bash
cd /mnt/c/Users/Lenovo/Desktop/YOLOvsMODEL && bash Deploy/setup_wsl.sh
```

（`sudo` 提示密码时输入你刚设置的 Ubuntu 密码）

**脚本会自动做 7 件事**（全程约 15~25 分钟，主要看网速）：

| 步骤 | 做什么 | 预计 |
|---|---|---|
| 1 | 把仓库复制到 WSL 原生目录 `~/YOLOvsMODEL`（排除 4.3GB `.cache`、Report、旧数据） | 10~30s |
| 2 | apt 换清华源，装 `docker.io` + `docker-compose-v2` | 1~3min |
| 3 | 写 `/etc/docker/daemon.json` 镜像加速（3 个源），启动 Docker | 10s |
| 4 | 装 Ollama（`ollama.com/install.sh`），配 `OLLAMA_HOST=0.0.0.0:11434` / `OLLAMA_KEEP_ALIVE=30m` / `OLLAMA_CONTEXT_LENGTH=8192` | 1~2min |
| 5 | `ollama pull qwen3-vl:2b-instruct`（约 1.9GB） | 2~5min |
| 6 | 生成 `Deploy/.env`（随机 `SECRET_KEY`），建 `data/results` | 1s |
| 7 | `docker compose -f docker-compose.yml -f docker-compose.wsl.yml up -d --build`，起 5 个容器，等健康检查 | 5~10min |

看到下面这段就成功了：

```
==================================================
 启动完成！Windows 浏览器打开： http://localhost/  （或 http://localhost:8080/）
 登录：demo / demo123456   示例图：000000366225.jpg / 000000465718.jpg
==================================================
```

## 3. 第 3 步：打开网页测试

1. 在 **Windows 浏览器**打开 `http://localhost/`（不行就 `http://localhost:8080/`）
2. 登录 `demo / demo123456`
3. 下拉选示例 `000000366225.jpg` → **🚀 开始对比**
   - 首次约 20~40 秒（Ollama 在加载模型），之后约 5~15 秒
   - 左图 YOLO 检测框（3 个，漏手机）、右图 VLM 面板（4 件全对）、下方对照表 + VLM JSON、底部历史记录
4. 再选 `000000465718.jpg`：GT 7 / YOLO 7 / VLM 6

## 4. 日常使用

```bash
# 重启电脑/WSL 后恢复（快，10~30 秒；模型已在磁盘）
cd ~/YOLOvsMODEL/Deploy && bash start_wsl.sh

# 改了 Windows 侧代码后（把新代码同步进 WSL，再重新构建）
cp -a /mnt/c/Users/Lenovo/Desktop/YOLOvsMODEL/Code /mnt/c/Users/Lenovo/Desktop/YOLOvsMODEL/Deploy ~/YOLOvsMODEL/
cd ~/YOLOvsMODEL/Deploy && bash start_wsl.sh --build

# 日常运维
cd ~/YOLOvsMODEL/Deploy
dc() { docker compose -f docker-compose.yml -f docker-compose.wsl.yml "$@"; }
dc ps                       # 5 个容器状态
dc logs -f api worker       # 后端/任务日志
dc logs -f nginx            # 反向代理日志
dc restart api worker       # 重启
dc down                     # 停掉（data 卷数据保留）
curl -s http://localhost:8080/api/health
ollama list ; ollama ps     # 模型与显存占用
```

## 5. 架构（WSL2 版）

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
        └───────── VLM → http://host.docker.internal:11434/v1
                          = WSL 宿主机上的 Ollama（qwen3-vl:2b-instruct，GPU 优先/CPU 兜底）
   redis（容器）─ RQ 消息队列：POST /api/compare 入队 → worker 消费 → 结果写库 → 前端轮询
   SQLite：/data/app.db（Deploy/data 卷，SQLite WAL）
```

与云服务器版（`docs/04`）、Codespaces 版（`docs/05`）相比：**只多了 `Deploy/docker-compose.wsl.yml` 覆盖文件**（把 VLM 指向 WSL 宿主机 Ollama、加 `host.docker.internal` 映射、pip 清华源、nginx 加 8080）。代码一行没改。

## 6. 演示视频分镜（Linux + Docker 版，约 4 分钟）

| 时间 | 画面（WSL Ubuntu 终端 / 浏览器） | 口播要点 |
|---|---|---|
| 0:00–0:25 | `uname -a`、`cat /etc/os-release \| head -2`、`docker --version`、`docker compose version` | 「这是 WSL2 里的 Ubuntu Linux 环境，Docker 与 Compose 已装好」 |
| 0:25–0:50 | `cd ~/YOLOvsMODEL/Deploy && docker compose -f docker-compose.yml -f docker-compose.wsl.yml ps` | 「五个容器：nginx 反向代理、Gradio 前端、FastAPI 后端、RQ worker、redis 消息队列；大模型是本机的 Ollama」 |
| 0:50–1:10 | `docker compose ... logs --tail 15 api worker`、`ollama list` | 「API/worker 启动日志；本地模型 qwen3-vl:2b-instruct，不需要 API Key」 |
| 1:10–1:30 | 浏览器 `http://localhost/` → 登录 demo | 「JWT 登录；任务按用户隔离并写入 SQLite」 |
| 1:30–2:30 | 选 `000000366225.jpg` → 开始对比 | 「提交任务入队 → worker 异步处理（YOLO 容器内 CPU + Ollama 本地 VLM）→ 页面轮询；左边 YOLO 框、右边 VLM 清单、下方 GT/YOLO/VLM 对照表；VLM 补上了 YOLO 漏掉的手机」 |
| 2:30–3:05 | 再选 `000000465718.jpg` | 「第二个案例：YOLO 总数 7 对、VLM 6 件漏一个键盘——两种方案互补」 |
| 3:05–3:30 | 底部历史记录；打开 `http://localhost:8080/api/docs` | 「结果写入 SQLite 可查历史；后端有 Swagger 接口文档」 |
| 3:30–3:55 | 回终端 `docker compose ... logs --tail 15 worker`、`ollama ps` | 「任务生产与消费、结果返回都能在日志里看到；模型在显存/内存中驻留」 |

## 7. 排错

| 现象 | 处理 |
|---|---|
| `wsl --install` 报错/卡住 | 换管理员终端重试；`wsl --update --web-download`；或 Microsoft Store 装 Ubuntu 24.04；把报错发我 |
| `sudo: command not found` / 脚本无权限 | 确认是在 **Ubuntu 终端**里（不是在 PowerShell）；脚本用 `bash Deploy/setup_wsl.sh` 运行 |
| apt 很慢/超时 | 脚本已换清华源；重跑 `sudo apt-get update`；仍慢可换阿里云源 |
| 拉 `python:3.11-slim` / `nginx` / `redis` 失败（EOF/timeout） | Docker Hub 被墙：确认 `/etc/docker/daemon.json` 有 `registry-mirrors`；`sudo systemctl restart docker`；可加 `https://hub.rat.dev` 或 `https://dockerproxy.net` 作为第 4 个源；`docker pull hello-world` 单测 |
| `permission denied ... docker.sock` | 前面加 `sudo`，或重开 Ubuntu 终端（已加入 docker 组） |
| Ollama 没起来 | `sudo journalctl -u ollama -n 50`；或无 systemd 时手动：`OLLAMA_HOST=0.0.0.0:11434 OLLAMA_KEEP_ALIVE=30m OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve >/tmp/ollama.log 2>&1 &` |
| `worker 访问 Ollama 失败` | 确认 `curl http://127.0.0.1:11434/api/tags` 通；Ollama 必须监听 `0.0.0.0:11434`；compose 有 `extra_hosts: host.docker.internal:host-gateway`；`docker compose ... exec worker python -c "import urllib.request;print(urllib.request.urlopen('http://host.docker.internal:11434/api/tags').status)"` |
| 模型下载慢/中断 | 再跑一次 `ollama pull qwen3-vl:2b-instruct`（断点续传） |
| 浏览器打不开 `http://localhost/` | 试 `http://localhost:8080/`；WSL 里 `hostname -I` 拿 IP 试 `http://<ip>/`；`docker compose ... ps` 看 nginx 是否 Up；Windows 防火墙允许 WSL |
| 网页 502 | api/web 未就绪：`docker compose ... logs --tail 50 api web`；等 `curl http://localhost:8080/api/health` 返回 ok |
| 任务一直「处理中」 | `docker compose ... logs --tail 30 worker`；`docker compose ... ps redis worker`；Ollama 首次加载模型需 10~20 秒 |
| 任务失败 `VLM 请求失败/超时` | Ollama 未就绪或模型没下载完；把 `Deploy/.env` 的 `VLM_TIMEOUT` 调大后 `docker compose ... up -d`；看 `ollama logs` |
| 构建时 torch 下载慢 | `download.pytorch.org` 已测可达；慢可重试（Docker 有缓存）；或把 `Deploy/Dockerfile.api` 的 `TORCH_INDEX` 改成国内镜像 |
| 重启电脑后网页打不开 | 在 Ubuntu 终端 `cd ~/YOLOvsMODEL/Deploy && bash start_wsl.sh` |
| 改 Windows 侧代码没生效 | 同步到 WSL 副本：`cp -a /mnt/c/Users/Lenovo/Desktop/YOLOvsMODEL/Code /mnt/c/Users/Lenovo/Desktop/YOLOvsMODEL/Deploy ~/YOLOvsMODEL/`，再 `bash start_wsl.sh --build` |
| 磁盘占用 | 镜像约 2.5~3GB + 模型 1.9GB；`docker system df`；`docker builder prune -f` 可清构建缓存 |

## 8. 资源与成本

| 项 | 说明 |
|---|---|
| 费用 | **0 元**（WSL2、Docker、Ollama、模型、Python 包全部免费；无需任何账号/API Key） |
| 磁盘 | 建议预留 15GB 以上（Ubuntu 2~3GB + Docker 镜像 ~3GB + 模型 1.9GB + 数据） |
| 内存 | 构建时约 3~4GB，运行时约 5~6GB（含 Ollama 模型）；本机 32GB 充裕 |
| 首次时间 | WSL 安装 5~10 分钟 + 重启；脚本 15~25 分钟；之后重启 10~30 秒 |

## 9. 验收对照（第三阶段）

| 要求 | WSL2 部署版对应 |
|---|---|
| 复用第二阶段项目 → Web 应用 | FastAPI + SQLAlchemy + JWT + Gradio（`Code/api`、`Code/web`、`Code/inference`） |
| 网页复现双方案对比 | `http://localhost/`：同图上并排 YOLO 框 + VLM 清单、GT/YOLO/VLM 对照表、VLM 原始 JSON、历史记录 |
| **Linux + Docker 部署服务器** | WSL2 Ubuntu + Docker Engine，`docker compose` 起 5 个容器（nginx/web/api/worker/redis）；`/api/health` 与真实对比任务验证联通 |
| 演示网页运行与项目启动过程 | 第 6 节视频脚本（Linux 环境、Docker 版本、服务状态、日志、浏览器流程） |
| 学习点 | FastAPI ✓ SQLAlchemy ✓ Gradio ✓ Linux ✓ Docker/Compose/数据挂载 ✓ nginx ✓ JWT ✓ Redis+RQ 消息队列 ✓ |
| 仓库/文档/视频/创新 | 仓库小步提交；docs/04~07 + README；视频按第 6 节；本地 Ollama 替代云端 API 属自主拓展 |
