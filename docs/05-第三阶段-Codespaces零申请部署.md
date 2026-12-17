# 第三阶段 · Z3 零申请部署：GitHub Codespaces + 本地 Ollama 视觉大模型

> 不需要实名领云服务器，不需要注册任何 API Key，本地也不用装 Docker。
> 浏览器打开 GitHub Codespaces 就能得到 **Linux + Docker** 环境，运行同一套项目；
> 大模型用 **Ollama 本地模型 `qwen3-vl:2b-instruct`**（约 1.9GB，CPU 推理，免费），YOLOv8 在容器内 CPU 推理。
> Codespaces 免费额度内 **0 元**；免费端口转发会给一个公网 HTTPS 地址，可直接发给别人看/录视频。

---

## 0. 你要做的 4 步（总耗时约 15~25 分钟）

1. **`git push`**（把这次新增的 `.devcontainer/`、`Deploy/docker-compose.codespace.yml`、`Deploy/codespace.env.example`、`docs/05` 推上去）
2. 打开仓库 <https://github.com/KJGBSJ123/YOLOvsMODEL> → 点绿色 **`<> Code`** → **Codespaces** 标签 → **Create codespace on main**（机器自动选 4 核 16GB）
3. 等 Codespace 建好（1~2 分钟，自动生成 `Deploy/.env`），在终端运行：
   ```bash
   bash .devcontainer/start.sh
   ```
   （构建镜像 + 启动 6 个服务 + 下载 1.9GB 模型，首次约 8~15 分钟；脚本会显示每一步进度）
4. 脚本结束后，在 VS Code 的 **PORTS** 面板点 **80** 端口的地球图标（或直接打开脚本打印的 `https://<codespace名>-80.app.github.dev/`）→ 登录 `demo / demo123456` → 选示例 `000000366225.jpg` → 开始对比。

> 想给别人（评委/老师）看：PORTS 面板里右键 80 端口 → **Port Visibility → Public**（`start.sh` 也会尝试自动设为 Public）；
> 之后任何人用那个 `https://...-80.app.github.dev` 地址都能打开（需要 Codespace 处于运行中）。

---

## 1. 为什么这样可以满足第三阶段

| 考核要求 | Z3 里怎么体现 |
|---|---|
| 复用第二阶段对比项目，改造成可操作的 **Web 应用** | 同一套 `Code/inference/` + `Code/api/`（FastAPI + SQLAlchemy + JWT + RQ）+ `Code/web/`（Gradio） |
| 网页中复现双方案对比（同一图片，并排展示 YOLO 与多模态大模型结果） | 页面上传/选示例 → 并排对比图（YOLO 框 + VLM 面板）+ 逐类 GT/YOLO/VLM 表 + VLM 原始 JSON |
| 用 **Linux + Docker** 部署，页面、接口与模型正常联通 | Codespaces 本身是 Linux 容器环境；`docker compose` 起 6 个容器：`nginx / web / api / worker / redis / ollama`，全部真实运行 |
| 展示网页运行与项目启动过程（服务器环境、依赖、启动步骤） | 录视频：Codespace 终端里 `uname -a`、`docker --version`、`docker compose ... ps`、`logs`，再浏览器演示 |
| 学习点：Python Web / Linux / Docker / nginx / JWT / 消息队列 | 全部保留：FastAPI、SQLAlchemy（SQLite WAL）、JWT 登录、Redis + RQ 异步队列、nginx 反向代理 + 静态资源 |
| 仓库历史 / 文档 / 视频 / 创新 | 已有仓库历史与文档；本次在 `docs/05` 补充；视频按第 4 节录制；本地 Ollama 替代云端 API 属自主拓展 |

**架构（和 `docs/04` 完全一样，只是把「云端 VLM API」换成「本机 Ollama」）：**

```
浏览器 ──https://<codespace>-80.app.github.dev──▶ Codespaces(Linux) 端口转发 :80
                                                       │
                                              ┌────────▼────────┐
                                              │ nginx (docker)  │
                                              └──┬───┬───┬───┬──┘
                        /api/ ───────────────────┘   │   │   └─── /media/、/samples/（静态）
                                                       │   └──────── /  → web(Gradio) :7860
                                                       ▼
                                              api(FastAPI) :8000 ──enqueue──▶ redis ◀── worker
                                              │  SQLAlchemy /data/app.db         │
                                              │                                 ├─ YOLOv8 (CPU, 容器内)
                                              └─────────────────────────────────┴─ VLM → http://ollama:11434/v1
```

- Codespaces 里 Docker 跑在 **docker-in-docker**（`.devcontainer/devcontainer.json` 里的 `docker-in-docker:2` feature）
- `ollama` 容器用官方 `ollama/ollama` 镜像；模型 `qwen3-vl:2b-instruct`（Q4_K_M，约 1.9GB）存在卷 `ollama-data` 里
- worker 的 `VLM_BASE_URL=http://ollama:11434/v1`（`Deploy/docker-compose.codespace.yml` 里覆盖），不需要 API Key

---

## 2. 免费额度与注意

| 项 | 说明 |
|---|---|
| 计费 | 个人账号免费：每月 **120 core-hours** + 15 GB-month 存储。本项目机器 4 核 16GB → 约 **30 小时/月**；建 Codespace 时 GitHub 会自动按 `hostRequirements` 选 4 核 16GB |
| 不用时 | 到 <https://github.com/codespaces> 点 **Stop**（只是停止，模型/镜像保留，下次继续）或 **Delete**（清空，下次重新构建） |
| 自动停止 | 闲置约 30 分钟自动停止；**重启 Codespace 后在终端再跑一次 `bash .devcontainer/start.sh`** 即可（幂等：镜像已缓存、模型在卷里，通常 1~2 分钟恢复） |
| 花费 | 额度内 0 元；**别在 Billing 里开付费额度**，免费账号默认不会扣费 |
| 首次时间 | 首次建 Codespace 1~2 分钟；`start.sh` 首次 8~15 分钟（构建镜像 + 拉 1.9GB 模型）；之后重启很快 |
| 速度预期 | 本地 Ollama 在 4 核 CPU 上：第一张图约 20~40 秒（含模型加载），之后约 10~20 秒/张；YOLO 约 0.2~1 秒/张。页面轮询等待已放宽到 300 秒（`POLL_TIMEOUT=300`） |
| 公网访问 | 端口设为 Public 后任何人可访问 `https://<codespace>-80.app.github.dev`；**Codespace 停止后链接失效**（演示期间保持运行） |
| 网络 | 你的网络需要能打开 github.com / Codespaces（之前 `git push` 正常就基本没问题） |

> 演示前把 **Codespaces 空闲超时**调大：GitHub 右上角头像 → **Settings → Codespaces → Default idle timeout** → 改成 `120` 或 `240` 分钟，避免录视频时被自动停掉。

---

## 3. 详细操作步骤

### 3.1 推送代码

```powershell
cd C:\Users\Lenovo\Desktop\YOLOvsMODEL
git push
```

### 3.2 创建 Codespace

1. 浏览器打开 <https://github.com/KJGBSJ123/YOLOvsMODEL>
2. 点绿色 **`<> Code`** → 切到 **Codespaces** 标签 → **Create codespace on main**
3. 机器类型：devcontainer 的 `hostRequirements` 会自动选 **4 核 16GB**（若让你选，选 4-core / 16GB；2 核 8GB 也能跑但会慢很多）
4. 等 1~2 分钟，浏览器打开 VS Code Web 界面；`postCreateCommand` 会自动执行 `.devcontainer/setup.sh`（生成 `Deploy/.env`，日志里能看到 `[setup] 已生成 Deploy/.env`）

### 3.3 一键启动

在 VS Code 里按 `` Ctrl+` `` 打开终端（Terminal → New Terminal），运行：

```bash
cd /workspaces/YOLOvsMODEL
bash .devcontainer/start.sh
```

脚本做的 5 件事（都有进度输出）：

1. 检查 Docker daemon
2. `docker compose -f docker-compose.yml -f docker-compose.codespace.yml up -d --build`
   （构建 `api`/`worker` 镜像：torch CPU + ultralytics + fastapi；构建 `web` 镜像：Gradio；启动 6 个服务）
3. 等 Ollama 就绪
4. `ollama pull qwen3-vl:2b-instruct`（约 1.9GB，2~5 分钟；已存在则跳过）
5. 等 `/api/health` 通过，尝试把 80 端口设为 Public，打印访问地址

看到下面这段就成功了：

```
==================================================
 启动完成！打开方式：
   地址：https://<codespace名>-80.app.github.dev/
   账号：demo / demo123456
   示例：000000366225.jpg（VLM 全对） / 000000465718.jpg（YOLO 更准）
==================================================
```

### 3.4 打开网页并测试

1. VS Code 底部/侧边 **PORTS** 标签（或 `Ctrl+Shift+P` → `Ports: Focus on Ports View`）→ 找到 **80** 端口 → 点地球图标 / 复制 Forwarded Address
2. 浏览器打开 → 页面标题「YOLO vs 视觉大模型 · 桌面物品清点（三阶段 Web 版）」
3. 登录：`demo` / `demo123456`（或点「注册新账号」）
4. 下拉框选示例 **`000000366225.jpg`**（iMac 桌面：GT 4 件）→ 点 **🚀 开始对比**
   - 首次会等 20~40 秒（Ollama 加载模型），之后约 10~20 秒
   - 结果：左 YOLO 检测框（3 个框，漏了手机）、右 VLM 面板（4 件全对）、下方逐类 GT/YOLO/VLM 对照表、VLM 原始 JSON、右侧历史记录
5. 再选 **`000000465718.jpg`**（双屏桌面：GT 7 件）→ 开始对比：YOLO 7 件、VLM 6 件（漏 1 个键盘）

> 若 PORTS 面板里 80 端口显示为 "Private"：右键 → **Port Visibility → Public**，把地址复制到普通浏览器（不登录 GitHub 也能打开）。

### 3.5 常用命令（在 Codespace 终端）

```bash
cd /workspaces/YOLOvsMODEL/Deploy
dc() { docker compose -f docker-compose.yml -f docker-compose.codespace.yml "$@"; }
dc ps                                   # 6 个容器状态
dc logs -f api worker                   # 后端/任务日志
dc logs --tail 30 ollama                # 本地大模型日志
dc exec -T ollama ollama list           # 已下载的模型
dc restart api worker                   # 重启
bash /workspaces/YOLOvsMODEL/.devcontainer/start.sh   # 一键恢复（重启 Codespace 后）
```

---

## 4. 演示视频分镜（第三阶段 · Z3 版，约 4 分钟）

| 时间 | 画面 | 口播要点 |
|---|---|---|
| 0:00–0:25 | Codespace 终端：`uname -a`、`docker --version`、`docker compose version` | 「这是 GitHub Codespaces 提供的 Linux 环境，Docker + Compose 已就绪；不需要申请服务器」 |
| 0:25–0:50 | `dc ps`（6 个容器：nginx / web / api / worker / redis / ollama） | 「用 Docker Compose 起 6 个服务：反向代理、前端、后端接口、异步消费者、消息队列、本地视觉大模型」 |
| 0:50–1:10 | 可选：`git log --oneline -5`、`ls Deploy` | 「复用第二阶段对比项目，代码按 inference / api / web / deploy 分层」 |
| 1:10–1:30 | 浏览器打开 `https://...-80.app.github.dev/` → 登录 `demo / demo123456` | 「JWT 登录，后端签发并校验 token；任务按用户隔离」 |
| 1:30–2:30 | 选示例 `000000366225.jpg` → 点开始对比（等待期间说「本地 CPU 模型约 20~40 秒」） | 「提交任务 → 入队 → worker 异步处理（YOLO 本地 CPU + Ollama 本地 VLM）→ 页面轮询；左边 YOLO 框、右边 VLM 清单、下方 GT/YOLO/VLM 对照表；VLM 补上了 YOLO 漏掉的手机」 |
| 2:30–3:10 | 再选 `000000465718.jpg` | 「第二个案例：YOLO 总数 7 对，VLM 6 件漏了一个键盘——两个方案互补」 |
| 3:10–3:35 | 右侧历史记录；浏览器打开 `https://...-80.app.github.dev/api/docs` | 「结果写入 SQLite，可查历史；后端有 Swagger 文档」 |
| 3:35–4:00 | 回终端 `dc logs --tail 15 worker`、`dc exec -T ollama ollama list` | 「任务生产/消费和结果返回都能在日志里看到；大模型是本地 Ollama 的 qwen3-vl:2b-instruct，完全不需要 API Key」 |

> 录前：把 Codespaces idle timeout 调到 120 分钟、先试跑一遍（模型已在内存）、关掉通知。

---

## 5. 与 Z1（云服务器 + 免费 API）的关系

**同一套代码**，只差两个文件：
- `Deploy/docker-compose.codespace.yml`（加 `ollama` 服务、把 worker 的 `VLM_*` 指向 Ollama、`PIP_INDEX` 用 PyPI 官方源、nginx 加 8080）
- `Deploy/codespace.env.example` → `Deploy/.env`（`VLM_BASE_URL=http://ollama:11434/v1`，无需 Key）

以后想换成云服务器（Z1）：按 `docs/04` 第 7 节，`cp Deploy/.env.example Deploy/.env` 填免费的智谱/百炼 Key，只跑主 compose 文件 `docker compose up -d --build` 即可，代码一行不用改。

---

## 6. 排错表

| 现象 | 排查 / 解决 |
|---|---|
| Codespaces 建不起来 / 一直转圈 | 换网络/代理；或检查 GitHub 账号 Codespaces 是否可用（有免费额度）；`hostRequirements` 要求 4 核 16GB，若账号机器不足可在创建页面选可用机型。**反复创建失败/连不上时改用本机直跑：[`06-第三阶段-本机Windows直跑.md`](06-第三阶段-本机Windows直跑.md)**（`python Code/local_start.py`，不用 Docker/云服务器/API Key） |
| `start.sh` 报 Docker 未就绪 | 终端执行 `sudo service docker start`，或重启 Codespace；确认 devcontainer feature 生效（`docker info` 有输出） |
| 构建失败（pip / torch 下载慢） | 重跑 `bash .devcontainer/start.sh`（Docker 有缓存）；确认 `PIP_INDEX=https://pypi.org/simple` 在 `.env` 里；查看 `docker compose ... build api` 输出 |
| 端口 80 打不开 | 看 PORTS 面板有没有 80；改用 **8080** 端口地址（`...-8080.app.github.dev`）；确认 `dc ps` 里 nginx 是 Up；浏览器地址要用 **https**；Public 才可免登录访问 |
| 打开网页 502 | api/web 未就绪：`dc logs --tail 50 api web`；等后端健康（`curl http://127.0.0.1:8080/api/health`） |
| 任务一直排队 / 卡在"处理中" | `dc logs --tail 30 worker`；`dc ps redis worker`；若 ollama 还在拉模型：`dc logs --tail 20 ollama` |
| 任务失败：`VLM 请求失败` / 超时 | 首次推理较慢，把 `Deploy/.env` 的 `VLM_TIMEOUT` 调大（如 300）后 `dc up -d`；或 `dc logs --tail 30 ollama` 看模型是否已下载完 |
| VLM JSON 解析失败 | 模型偶发输出解释文字：重跑一次；若持续截断可把 `.env` 的 `VLM_MAX_TOKENS` 调大（如 1536）或换 `qwen3-vl:4b-instruct`（更慢、更准，需 8GB+ 内存） |
| 内存不足 / 容器被杀 | 确认机器是 4 核 16GB（Codespace 页面可改机型：⋮ → Change machine type）；关掉 VS Code 里其他占内存的扩展 |
| Codespace 被自动停止 | 重新打开 Codespace → 终端 `bash .devcontainer/start.sh`（幂等恢复）；把 idle timeout 调大 |
| 免费额度用完 | 到 <https://github.com/codespaces> 停止不用的 Codespace；等下月额度或删掉重建；必要时每个 Codespace 只用几小时 |
| Codespace 删除后模型没了 | 正常，重新跑 `start.sh` 会重新下载（约 2~5 分钟） |

---

## 7. 交付物清单（第三阶段 · Z3）

| 文件 | 说明 |
|---|---|
| `.devcontainer/devcontainer.json` | Codespaces 配置：universal 镜像 + docker-in-docker + 4 核 16GB + 端口转发（80/8080/8000/11434）+ `postCreateCommand` |
| `.devcontainer/setup.sh` | 初始化：生成 `Deploy/.env`（自动随机 `SECRET_KEY`、VLM 指向本地 Ollama）、建 `Deploy/data/results` |
| `.devcontainer/start.sh` | 一键启动：构建 → 起 6 服务 → 拉 `qwen3-vl:2b-instruct` → 等健康 → 设端口 Public → 打印地址（幂等） |
| `Deploy/docker-compose.codespace.yml` | Compose 覆盖文件：加 `ollama` 服务；api/worker 的 `VLM_*` 指向 `http://ollama:11434/v1`；`PIP_INDEX` 用官方源；nginx 加 8080；`POLL_TIMEOUT=300` |
| `Deploy/codespace.env.example` | Codespaces 环境模板（无任何 API Key） |
| `Code/inference/vlm_api.py` | 兼容 Ollama：无 `VLM_API_KEY` 也算已配置、不带 `Authorization`、`reasoning` 字段兜底 |
| 本文件 | Z3 操作手册与排错表 |
