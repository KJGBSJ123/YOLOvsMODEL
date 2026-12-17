#!/usr/bin/env bash
# Codespaces 一键启动（零申请方案 Z3）：
#   构建镜像 → 启动 6 个服务（nginx / web / api / worker / redis / ollama）
#   → 下载本地 VLM 模型（qwen3-vl:2b-instruct，约 1.9GB）→ 等后端健康 → 输出访问地址
# 幂等：重启 Codespace 后再跑一次即可（模型缓存在 ollama-data 卷里，不用重新下载）。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/Deploy"

echo "=================================================="
echo " YOLOvsMODEL · 第三阶段 · Codespaces 一键启动"
echo "=================================================="

# 0) 等 Docker daemon 就绪；没起来就尝试自动拉起（docker-in-docker 有时要手动启动）
docker_ready() { docker info >/dev/null 2>&1; }
for i in $(seq 1 20); do
  if docker_ready; then break; fi
  echo "[0/5] 等待 Docker daemon 就绪... ($i/20)"
  sleep 2
done
if ! docker_ready; then
  echo "[0/5] Docker 未就绪，尝试自动启动（sudo service docker start）..."
  sudo service docker start >/dev/null 2>&1 || true
  sleep 5
fi
if ! docker_ready; then
  echo "[0/5] 仍无响应，尝试 docker-init / dockerd..."
  if [ -x /usr/local/share/docker-init.sh ]; then
    sudo nohup /usr/local/share/docker-init.sh >/tmp/docker-init.log 2>&1 &
    sleep 6
  fi
  if ! docker_ready; then
    sudo nohup dockerd >/tmp/dockerd.log 2>&1 &
    sleep 8
  fi
fi
if ! docker_ready; then
  for i in $(seq 1 20); do
    if docker_ready; then break; fi
    echo "[0/5] 仍等待 Docker daemon... ($i/20)"
    sleep 2
  done
fi
if ! docker_ready; then
  echo "[错误] Docker 未就绪。诊断信息："
  echo "--- docker info ---";       docker info 2>&1 | tail -5 || true
  echo "--- /tmp/dockerd.log ---";  tail -n 15 /tmp/dockerd.log 2>/dev/null || true
  echo "--- /tmp/docker-init.log ---"; tail -n 15 /tmp/docker-init.log 2>/dev/null || true
  echo "请手动尝试：sudo service docker start  或  sudo nohup dockerd >/tmp/dockerd.log 2>&1 &  然后重跑本脚本"
  exit 1
fi

# 1) 确保 .env 存在
if [ ! -f .env ]; then
  bash "$ROOT/.devcontainer/setup.sh"
fi

dc() { docker compose -f docker-compose.yml -f docker-compose.codespace.yml "$@"; }

# 2) 构建镜像并启动全部服务（首次约 3~8 分钟：装 torch CPU / ultralytics / gradio）
echo
echo "[1/5] 构建镜像并启动服务（首次较慢，约 3~8 分钟）..."
export PIP_INDEX="${PIP_INDEX:-https://pypi.org/simple}"
dc up -d --build

# 3) 等 Ollama 服务就绪
echo "[2/5] 等待 Ollama 服务就绪..."
OLLAMA_OK=0
for i in $(seq 1 60); do
  if dc exec -T ollama ollama list >/dev/null 2>&1; then OLLAMA_OK=1; break; fi
  sleep 2
done
if [ "$OLLAMA_OK" != "1" ]; then
  echo "[错误] Ollama 未就绪，查看日志："
  dc logs --tail 30 ollama
  exit 1
fi

# 4) 下载本地 VLM 模型（读 .env 里的 VLM_MODEL，默认 qwen3-vl:2b-instruct；幂等）
MODEL="$(grep -E '^VLM_MODEL=' .env | tail -1 | cut -d= -f2- | tr -d '\r' || true)"
MODEL="${MODEL:-qwen3-vl:2b-instruct}"
MODEL_BASE="${MODEL%%:*}"
OLLAMA_MODELS="$(dc exec -T ollama ollama list 2>/dev/null || true)"
case "$OLLAMA_MODELS" in
  *"$MODEL_BASE"*)
    echo "[3/5] 本地 VLM 模型 $MODEL 已存在，跳过下载"
    ;;
  *)
    echo "[3/5] 下载本地 VLM 模型 $MODEL（约 1.9GB，2~5 分钟）..."
    dc exec -T ollama ollama pull "$MODEL"
    ;;
esac

# 5) 等后端健康检查
echo "[4/5] 等待后端健康检查..."
HEALTH_OK=0
for i in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:8080/api/health >/dev/null 2>&1; then HEALTH_OK=1; break; fi
  if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then HEALTH_OK=1; break; fi
  sleep 2
done
if [ "$HEALTH_OK" = "1" ]; then
  echo "   /api/health -> $(curl -fsS http://127.0.0.1:8080/api/health 2>/dev/null || curl -fsS http://127.0.0.1:8000/api/health)"
else
  echo "   [警告] 健康检查未通过，查看日志："
  dc logs --tail 30 api
fi

# 6) 把 80 端口设为 Public（方便把链接发给别人看；失败就手动在 PORTS 面板改）
if [ -n "${CODESPACE_NAME:-}" ]; then
  echo "[5/5] 设置端口 80 为 Public（可选）..."
  if command -v gh >/dev/null 2>&1; then
    gh codespace ports visibility 80:public -c "$CODESPACE_NAME" >/dev/null 2>&1 \
      && echo "   已设为 Public" \
      || echo "   自动设置失败：请在 PORTS 面板右键 80 端口 → Port Visibility → Public"
  else
    echo "   未找到 gh 命令：请在 PORTS 面板右键 80 端口 → Port Visibility → Public"
  fi
fi

echo
echo "=================================================="
echo " 启动完成！打开方式："
if [ -n "${CODESPACE_NAME:-}" ]; then
  echo "   地址：https://${CODESPACE_NAME}-80.app.github.dev/"
  echo "   （或在 VS Code 的 PORTS 面板点 80 端口的地球图标；8080 是备用端口）"
else
  echo "   地址：http://127.0.0.1/  （本地运行）"
fi
echo "   账号：demo / demo123456"
echo "   示例：000000366225.jpg（VLM 全对） / 000000465718.jpg（YOLO 更准）"
echo "   说明：VLM 是本地 Ollama 模型（CPU，约 10~30 秒/张），等页面出结果即可"
echo "=================================================="
