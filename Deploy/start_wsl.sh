#!/usr/bin/env bash
# ============================================================================
# WSL2 一键启动 / 重启（Docker Engine + 5 个容器：nginx / web / api / worker / redis）
# VLM 使用 Windows 宿主机上的本地 Qwen3-VL（Code/local_vlm_server.py，端口 18080，GPU 加速）
#
# 用法（在 WSL Ubuntu 终端里）：
#   cd ~/YOLOvsMODEL/Deploy && bash start_wsl.sh            # 启动/恢复（快）
#   bash start_wsl.sh --build                               # 首次或改了代码/镜像后重建
# 前提：Windows 上开着一个终端在跑：
#   cd C:\Users\Lenovo\Desktop\YOLOvsMODEL
#   python Code\local_vlm_server.py --host 0.0.0.0 --port 18080
# 然后 Windows 浏览器打开：http://localhost/  （或 http://localhost:8080/）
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

# 0) Windows 主机 IP（WSL 默认网关）+ Windows 本地 VLM 连通性
WIN_IP="$(ip route show default 2>/dev/null | awk '{print $3}' | head -1)"
export WINDOWS_HOST_IP="${WIN_IP:-127.0.0.1}"
echo "[info] Windows 主机 IP（WSL 网关）= $WINDOWS_HOST_IP"
if ! curl -fsS -m 6 "http://$WINDOWS_HOST_IP:18080/health" >/dev/null 2>&1; then
  echo ""
  echo "[错误] 连不上 Windows 上的本地 VLM 服务（http://$WINDOWS_HOST_IP:18080/health）"
  echo "请先做两件事（第一次需要；之后每次开机只需第 2 件）："
  echo "  1) 【管理员 PowerShell】放行防火墙（一次即可）："
  echo "     New-NetFirewallRule -DisplayName \"YOLOvsMODEL LocalVLM 18080\" -Direction Inbound -Protocol TCP -LocalPort 18080 -Action Allow"
  echo "  2) 【Windows 的 Anaconda Prompt，先 conda activate desk-yolo】启动 VLM（保持窗口开着）："
  echo "     cd C:\\Users\\Lenovo\\Desktop\\YOLOvsMODEL"
  echo "     python Code\\local_vlm_server.py --host 0.0.0.0 --port 18080"
  echo "  看到它打印 Ready 后再重跑本脚本；如果旧的 python Code\\local_start.py 还开着（占 18080），先 Ctrl+C 停掉"
  echo ""
  exit 1
fi
echo "[ok] Windows 本地 VLM 可达（http://$WINDOWS_HOST_IP:18080）"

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
if ! (docker info 2>/dev/null || $SUDO docker info 2>/dev/null) | grep -q "Registry Mirrors"; then
  echo "[提示] 未检测到 Docker 镜像加速：先跑一次 bash setup_wsl.sh（或写 /etc/docker/daemon.json 后重启 docker），否则拉镜像会失败"
fi
echo "[ok] Docker 就绪"

# 2) 容器
if [ "$BUILD_FLAG" = "--build" ]; then
  echo "== 构建镜像并启动 5 个容器（首次 5~12 分钟：拉 python/nginx/redis 镜像 + 装 torch CPU/gradio） =="
  dc up -d --build || { echo "[错误] compose 构建/启动失败（看上面的日志）"; exit 1; }
else
  echo "== 启动 5 个容器 =="
  dc up -d || { echo "[错误] compose 启动失败（看上面的日志）"; exit 1; }
fi

# 3) 等健康检查
echo "== 刷新 nginx 并等后端健康检查 =="
# nginx 启动时会缓存上游解析结果；api 容器被重建换 IP 后需要 reload 才生效（nginx.conf 里也配了动态 resolver 双保险）
dc restart nginx >/dev/null 2>&1 || true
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

# 4) worker 能否访问 Windows VLM（容器 → Windows 主机）
if dc exec -T worker python -c "import urllib.request;print('  [ok] worker -> Windows VLM 连通（HTTP', urllib.request.urlopen('http://$WINDOWS_HOST_IP:18080/health',timeout=8).status, '）')" 2>/dev/null; then
  :
else
  echo "  [警告] worker 访问 Windows VLM 失败：确认 VLM 监听 0.0.0.0、防火墙已放行 18080；看 dc logs --tail 20 worker"
fi

echo
echo "=================================================="
echo " 启动完成！Windows 浏览器打开： http://localhost/  （或 http://localhost:8080/）"
echo " 登录：demo / demo123456   示例图：000000366225.jpg / 000000465718.jpg"
echo " 说明：VLM = Windows 上的本地 Qwen3-VL（GPU，约 3~5 秒/张）；YOLO 在 worker 容器内 CPU 跑"
echo " 提醒：Windows 那个 VLM 终端窗口别关；重启电脑后先开 VLM，再跑本脚本"
echo " 常用命令（在 ~/YOLOvsMODEL/Deploy）："
echo "   docker compose -f docker-compose.yml -f docker-compose.wsl.yml ps"
echo "   docker compose -f docker-compose.yml -f docker-compose.wsl.yml logs --tail 20 worker"
echo "   docker compose -f docker-compose.yml -f docker-compose.wsl.yml logs --tail 20 nginx"
echo "=================================================="
