#!/usr/bin/env bash
# ============================================================================
# WSL2 一键准备（只需跑一次）：把仓库复制到 WSL 原生目录 + 装 Docker/Compose +
# 配 Docker Hub 镜像加速（国内直连不通）+ 装 Ollama + 拉本地 VLM 模型 + 构建启动
#
# 用法（在 WSL Ubuntu 终端里）：
#   cd /mnt/c/Users/Lenovo/Desktop/YOLOvsMODEL && bash Deploy/setup_wsl.sh
# 之后重启只需： cd ~/YOLOvsMODEL/Deploy && bash start_wsl.sh
# ============================================================================
set -uo pipefail

SRC="/mnt/c/Users/Lenovo/Desktop/YOLOvsMODEL"
WORK="${YOLO_WORK:-$HOME/YOLOvsMODEL}"
SUDO=""
[ "$(id -u)" -ne 0 ] && SUDO="sudo"
MIRRORS='{"registry-mirrors": ["https://docker.m.daocloud.io", "https://docker.1ms.run", "https://docker.xuanyuan.me"], "log-driver": "json-file", "log-opts": {"max-size": "10m", "max-file": "3"}}'

step() { echo; echo "================ $* ================"; }

# ---------------------------------------------------------------------------
step "[1/7] 复制仓库到 WSL 原生目录：$WORK（排除 .cache 4.3GB / Report / 旧数据）"
if [ -f "$WORK/Code/local_start.py" ] && [ -d "$WORK/Deploy" ]; then
  echo "  已存在，跳过复制（如需同步最新代码：cp -a $SRC/Code $SRC/Deploy $WORK/ ）"
else
  mkdir -p "$WORK"
  for d in Code Dataset Model Results Compare docs Deploy env prompts; do
    if [ -d "$SRC/$d" ]; then cp -a "$SRC/$d" "$WORK/"; fi
  done
  cp -a "$SRC/.dockerignore" "$SRC/.gitignore" "$WORK/" 2>/dev/null || true
  # 清掉从 Windows 带过来的本机运行数据（SQLite/上传/结果图），WSL 里重新生成干净的库
  rm -rf "$WORK/Deploy/data" "$WORK/Deploy/.env"
  echo "  复制完成：$(du -sh "$WORK" 2>/dev/null | cut -f1)"
fi
cd "$WORK/Deploy" || { echo "[错误] 进不去 $WORK/Deploy"; exit 1; }

# ---------------------------------------------------------------------------
step "[2/7] 配置 apt 清华源 + 安装 Docker 与 Compose"
if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then
  $SUDO sed -i 's|http://archive.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g; s|http://security.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' /etc/apt/sources.list.d/ubuntu.sources || true
elif [ -f /etc/apt/sources.list ]; then
  $SUDO sed -i 's|http://archive.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g; s|http://security.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' /etc/apt/sources.list || true
fi
$SUDO apt-get update -y || { echo "[错误] apt update 失败（检查网络/系统时间）"; exit 1; }
$SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io curl ca-certificates zstd || { echo "[错误] 安装 docker.io 失败"; exit 1; }
$SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y docker-compose-v2 >/dev/null 2>&1 || true
if ! docker compose version >/dev/null 2>&1; then
  echo "  用 apt 装的 Compose 不可用，改为下载 compose 插件..."
  $SUDO mkdir -p /usr/local/lib/docker/cli-plugins
  $SUDO curl -fsSL https://github.com/docker/compose/releases/latest/download/docker-compose-linux-x86_64 \
    -o /usr/local/lib/docker/cli-plugins/docker-compose || { echo "[错误] 下载 compose 插件失败"; exit 1; }
  $SUDO chmod +x /usr/local/lib/docker/cli-plugins/docker-compose || { echo "[错误] 授权 compose 插件失败"; exit 1; }
fi
docker compose version >/dev/null 2>&1 || { echo "[错误] docker compose 仍不可用"; exit 1; }
$SUDO usermod -aG docker "$USER" 2>/dev/null || true
echo "  $(docker --version) ; $(docker compose version)"

# ---------------------------------------------------------------------------
step "[3/7] 配置 Docker Hub 镜像加速并启动 Docker"
if [ ! -f /etc/docker/daemon.json ]; then
  $SUDO mkdir -p /etc/docker
  printf '%s\n' "$MIRRORS" | $SUDO tee /etc/docker/daemon.json >/dev/null
  echo "  已写入 /etc/docker/daemon.json（daocloud / 1ms / xuanyuan 三个镜像源）"
else
  echo "  已有 /etc/docker/daemon.json，保留原配置（若拉镜像失败请检查 registry-mirrors）"
fi
if command -v systemctl >/dev/null 2>&1 && systemctl is-system-running >/dev/null 2>&1; then
  $SUDO systemctl enable --now docker >/dev/null 2>&1 || $SUDO systemctl restart docker
else
  $SUDO service docker start >/dev/null 2>&1 || $SUDO nohup dockerd >/tmp/dockerd.log 2>&1 &
fi
for i in $(seq 1 40); do
  if docker info >/dev/null 2>&1 || $SUDO docker info >/dev/null 2>&1; then break; fi
  sleep 1
done
if ! docker info >/dev/null 2>&1 && ! $SUDO docker info >/dev/null 2>&1; then
  echo "[错误] Docker 没起来：试 sudo service docker start 或看 /tmp/dockerd.log"
  exit 1
fi
echo "  Docker 就绪"

# ---------------------------------------------------------------------------
step "[4/7] 安装 Ollama（本地视觉大模型服务）"
if ! command -v ollama >/dev/null 2>&1; then
  curl -fsSL https://ollama.com/install.sh | sh || echo "  安装脚本返回非 0（可能没有 systemd），继续检查 ollama 是否可用..."
fi
if ! command -v ollama >/dev/null 2>&1; then
  echo "[错误] Ollama 安装失败（检查是否可访问 ollama.com）"
  exit 1
fi
# 让 Ollama 监听 0.0.0.0:11434（Docker 容器要通过 host.docker.internal 访问），并保留模型/上下文
$SUDO mkdir -p /etc/systemd/system/ollama.service.d 2>/dev/null || true
$SUDO tee /etc/systemd/system/ollama.service.d/override.conf >/dev/null <<'EOF' 2>/dev/null || true
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
Environment="OLLAMA_KEEP_ALIVE=30m"
Environment="OLLAMA_CONTEXT_LENGTH=8192"
EOF
$SUDO systemctl daemon-reload >/dev/null 2>&1 || true
$SUDO systemctl restart ollama >/dev/null 2>&1 || true
sleep 2
if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "  systemd 没把 Ollama 拉起来，改为手动后台启动..."
  OLLAMA_HOST=0.0.0.0:11434 OLLAMA_KEEP_ALIVE=30m OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve >/tmp/ollama.log 2>&1 &
  sleep 3
fi
for i in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then break; fi
  sleep 1
done
if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "[错误] Ollama 没起来：看 /tmp/ollama.log（手动：OLLAMA_HOST=0.0.0.0:11434 nohup ollama serve &）"
  exit 1
fi
GPU="未检测到 nvidia-smi（将用 CPU，仍可运行但较慢）"
if command -v nvidia-smi >/dev/null 2>&1; then GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"; fi
echo "  Ollama 就绪；GPU：$GPU"

# ---------------------------------------------------------------------------
step "[5/7] 下载本地 VLM 模型 qwen3-vl:2b-instruct（约 1.9GB）"
MODEL="qwen3-vl:2b-instruct"
if ollama list 2>/dev/null | grep -q "qwen3-vl"; then
  echo "  已有 qwen3-vl 模型，跳过下载"
else
  ollama pull "$MODEL" || { echo "[错误] 模型下载失败（检查 registry.ollama.ai 网络）"; exit 1; }
fi

# ---------------------------------------------------------------------------
step "[6/7] 生成 Deploy/.env 与数据目录"
if [ ! -f .env ]; then
  cp wsl.env.example .env || { echo "[错误] 找不到 wsl.env.example"; exit 1; }
  SECRET="$(python3 -c 'import secrets;print(secrets.token_hex(24))' 2>/dev/null || openssl rand -hex 24)"
  sed -i "s|change-me|$SECRET|" .env
  echo "  已生成 .env（随机 SECRET_KEY；VLM 指向 host.docker.internal:11434）"
else
  echo "  .env 已存在，保留"
fi
mkdir -p data/results

# ---------------------------------------------------------------------------
step "[7/7] 构建镜像并启动 5 个容器（nginx / web / api / worker / redis；首次约 5~10 分钟）"
bash "$PWD/start_wsl.sh" --build
