#!/usr/bin/env bash
# ============================================================================
# WSL2 一键准备（只需跑一次）：同步仓库到 WSL 原生目录 + 装 Docker/Compose +
# 配 Docker Hub 镜像加速（国内直连不通）+ 构建并启动 5 个容器（VLM 用 Windows 上的本地 Qwen3-VL）
#
# 说明：
#   - WSL 里 github.com 不通、Docker Hub 直连也不通 → 镜像走加速源（小镜像 python/nginx/redis 没问题）；
#   - 大镜像 ollama/ollama 经加速源拉取会卡住 → VLM 直接复用 Windows 上已跑通的本地 Qwen3-VL（GPU），
#     容器通过 WSL 网关 IP 访问 Windows 的 18080 端口（需防火墙放行 + Windows 上先启动 local_vlm_server.py）。
#
# 用法（在 WSL Ubuntu 终端里）：
#   （先在 Windows 上启动 VLM，见下）
#   cd /mnt/c/Users/Lenovo/Desktop/YOLOvsMODEL && bash Deploy/setup_wsl.sh
# 之后重启： cd ~/YOLOvsMODEL/Deploy && bash start_wsl.sh
# ============================================================================
set -uo pipefail

SRC="/mnt/c/Users/Lenovo/Desktop/YOLOvsMODEL"
WORK="${YOLO_WORK:-$HOME/YOLOvsMODEL}"
SUDO=""
[ "$(id -u)" -ne 0 ] && SUDO="sudo"
MIRRORS='{"registry-mirrors": ["https://docker.m.daocloud.io", "https://docker.1ms.run", "https://docker.xuanyuan.me"], "log-driver": "json-file", "log-opts": {"max-size": "10m", "max-file": "3"}}'

step() { echo; echo "================ $* ================"; }

# ---------------------------------------------------------------------------
step "[1/5] 同步仓库到 WSL 原生目录：$WORK"
if [ ! -f "$WORK/Code/local_start.py" ] || [ ! -d "$WORK/Deploy" ]; then
  mkdir -p "$WORK"
  for d in Code Dataset Model Results Compare docs Deploy env prompts; do
    if [ -d "$SRC/$d" ]; then cp -a "$SRC/$d" "$WORK/"; fi
  done
  cp -a "$SRC/.dockerignore" "$SRC/.gitignore" "$WORK/" 2>/dev/null || true
  rm -rf "$WORK/Deploy/data" "$WORK/Deploy/.env"
  echo "  首次复制完成：$(du -sh "$WORK" 2>/dev/null | cut -f1)"
else
  echo "  已存在，同步最新 Code 与 Deploy 脚本..."
  cp -a "$SRC/Code/." "$WORK/Code/" 2>/dev/null || true
  for f in docker-compose.yml docker-compose.wsl.yml Dockerfile.api Dockerfile.web nginx.conf requirements-api.txt requirements-web.txt wsl.env.example setup_wsl.sh start_wsl.sh; do
    if [ -f "$SRC/Deploy/$f" ]; then cp -a "$SRC/Deploy/$f" "$WORK/Deploy/"; fi
  done
fi
cd "$WORK/Deploy" || { echo "[错误] 进不去 $WORK/Deploy"; exit 1; }

# ---------------------------------------------------------------------------
step "[2/5] 配置 apt 清华源 + 安装 Docker 与 Compose"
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
step "[3/5] 配置 Docker Hub 镜像加速并重启 Docker（让镜像源生效）"
if [ ! -f /etc/docker/daemon.json ]; then
  $SUDO mkdir -p /etc/docker
  printf '%s\n' "$MIRRORS" | $SUDO tee /etc/docker/daemon.json >/dev/null
  echo "  已写入 /etc/docker/daemon.json（daocloud / 1ms / xuanyuan 三个镜像源）"
else
  echo "  已有 /etc/docker/daemon.json，保留原配置"
fi
if command -v systemctl >/dev/null 2>&1 && systemctl is-system-running >/dev/null 2>&1; then
  $SUDO systemctl restart docker
else
  $SUDO service docker restart >/dev/null 2>&1 || { $SUDO service docker stop >/dev/null 2>&1 || true; $SUDO service docker start >/dev/null 2>&1 || $SUDO nohup dockerd >/tmp/dockerd.log 2>&1 & }
fi
for i in $(seq 1 40); do
  if docker info >/dev/null 2>&1 || $SUDO docker info >/dev/null 2>&1; then break; fi
  sleep 1
done
if ! docker info >/dev/null 2>&1 && ! $SUDO docker info >/dev/null 2>&1; then
  echo "[错误] Docker 没起来：试 sudo service docker start 或看 /tmp/dockerd.log"
  exit 1
fi
if (docker info 2>/dev/null || $SUDO docker info 2>/dev/null) | grep -q "Registry Mirrors"; then
  echo "  镜像加速已生效"
else
  echo "  [警告] 镜像加速未生效：sudo systemctl restart docker 后再试（否则拉镜像会失败）"
fi
echo "  Docker 就绪"

# ---------------------------------------------------------------------------
step "[4/5] 生成 Deploy/.env 与数据目录"
if [ ! -f .env ]; then
  cp wsl.env.example .env || { echo "[错误] 找不到 wsl.env.example"; exit 1; }
  SECRET="$(python3 -c 'import secrets;print(secrets.token_hex(24))' 2>/dev/null || openssl rand -hex 24)"
  sed -i "s|change-me|$SECRET|" .env
  echo "  已生成 .env（随机 SECRET_KEY）"
else
  echo "  .env 已存在，保留"
fi
mkdir -p data/results

# ---------------------------------------------------------------------------
step "[5/5] 构建并启动（首次 5~12 分钟；会先检查 Windows 上的本地 VLM 是否可达）"
echo "  提示：Windows 上需要已启动  python Code\\local_vlm_server.py --host 0.0.0.0 --port 18080"
bash "$PWD/start_wsl.sh" --build
