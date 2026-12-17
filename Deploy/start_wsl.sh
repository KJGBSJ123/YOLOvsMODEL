#!/usr/bin/env bash
# ============================================================================
# WSL2 一键启动 / 重启（Docker Engine + WSL 里的 Ollama + 5 个容器）
#
# 用法（在 WSL Ubuntu 终端里）：
#   cd ~/YOLOvsMODEL/Deploy && bash start_wsl.sh            # 启动/恢复（快）
#   bash start_wsl.sh --build                               # 改了代码/镜像后重新构建
# 然后 Windows 浏览器打开： http://localhost/  （或 http://localhost:8080/）
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")" || exit 1

SUDO=""
[ "$(id -u)" -ne 0 ] && SUDO="sudo"
BUILD_FLAG=""
[ "${1:-}" = "--build" ] && BUILD_FLAG="--build"

docker_ok() { docker info >/dev/null 2>&1 || $SUDO docker info >/dev/null 2>&1; }
dc() {
  if docker info >/dev/null 2>&1; then
    docker compose -f docker-compose.yml -f docker-compose.wsl.yml "$@"
  else
    $SUDO docker compose -f docker-compose.yml -f docker-compose.wsl.yml "$@"
  fi
}

# 1) Docker
if ! docker_ok; then
  echo "== 启动 Docker =="
  if command -v systemctl >/dev/null 2>&1 && systemctl is-system-running >/dev/null 2>&1; then
    $SUDO systemctl start docker >/dev/null 2>&1 || true
  fi
  if ! docker_ok; then
    $SUDO service docker start >/dev/null 2>&1 || $SUDO nohup dockerd >/tmp/dockerd.log 2>&1 &
  fi
  for i in $(seq 1 40); do
    if docker_ok; then break; fi
    sleep 1
  done
fi
if ! docker_ok; then
  echo "[错误] Docker 未运行：试 sudo service docker start（或看 /tmp/dockerd.log）"
  exit 1
fi
echo "[ok] Docker 就绪"

# 2) Ollama
if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "== 启动 Ollama（本地 VLM） =="
  if command -v systemctl >/dev/null 2>&1; then $SUDO systemctl start ollama >/dev/null 2>&1 || true; fi
  sleep 1
  if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    OLLAMA_HOST=0.0.0.0:11434 OLLAMA_KEEP_ALIVE=30m OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve >/tmp/ollama.log 2>&1 &
    sleep 3
  fi
fi
for i in $(seq 1 20); do
  if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then break; fi
  sleep 1
done
if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "[错误] Ollama 未运行：先跑一次 bash setup_wsl.sh，或看 /tmp/ollama.log"
  exit 1
fi
echo "[ok] Ollama 就绪"

# 3) 模型
MODEL="$(grep -E '^VLM_MODEL=' .env 2>/dev/null | tail -1 | cut -d= -f2- | tr -d '\r' || true)"
MODEL="${MODEL:-qwen3-vl:2b-instruct}"
if ! ollama list 2>/dev/null | grep -q "${MODEL%%:*}"; then
  echo "== 下载模型 $MODEL（约 1.9GB） =="
  ollama pull "$MODEL" || { echo "[错误] 拉模型失败"; exit 1; }
fi
echo "[ok] 模型 $MODEL"

# 4) 启动容器
echo "== 启动 5 个容器（nginx / web / api / worker / redis） =="
if [ "$BUILD_FLAG" = "--build" ]; then
  dc up -d --build || { echo "[错误] compose 构建/启动失败（看上面的日志）"; exit 1; }
else
  dc up -d || { echo "[错误] compose 启动失败"; exit 1; }
fi

# 5) 等健康检查
echo "== 等后端健康检查 =="
OK=0
for i in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:8080/api/health >/dev/null 2>&1 || curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    OK=1
    break
  fi
  sleep 2
done
if [ "$OK" = "1" ]; then
  echo "  /api/health -> $(curl -fsS http://127.0.0.1:8080/api/health 2>/dev/null || curl -fsS http://127.0.0.1:8000/api/health)"
else
  echo "  [警告] 健康检查未通过，看日志："
  dc logs --tail 30 api
  exit 1
fi

# 6) worker 能否访问 Ollama（走 host.docker.internal）
if dc exec -T worker python -c "import urllib.request;urllib.request.urlopen('http://host.docker.internal:11434/api/tags',timeout=8);print('  [ok] worker -> Ollama 连通')" 2>/dev/null; then
  :
else
  echo "  [警告] worker 访问 Ollama 失败：确认 Ollama 监听 0.0.0.0:11434（OLLAMA_HOST）且 compose 有 extra_hosts"
fi

echo
echo "=================================================="
echo " 启动完成！Windows 浏览器打开： http://localhost/  （或 http://localhost:8080/）"
echo " 登录：demo / demo123456   示例图：000000366225.jpg / 000000465718.jpg"
echo " 常用命令（在 ~/YOLOvsMODEL/Deploy）："
echo "   docker compose -f docker-compose.yml -f docker-compose.wsl.yml ps"
echo "   docker compose -f docker-compose.yml -f docker-compose.wsl.yml logs --tail 20 worker"
echo "   docker compose -f docker-compose.yml -f docker-compose.wsl.yml logs --tail 20 nginx"
echo " 如提示 docker 权限不足：前面加 sudo，或重开终端（已加入 docker 组）"
echo "=================================================="
