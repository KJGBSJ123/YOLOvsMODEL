#!/usr/bin/env bash
# Codespaces 初始化（postCreateCommand 自动执行，幂等）：
#   1) 生成 Deploy/.env（Codespaces 专用：VLM 走本地 Ollama，不需要任何 API Key）
#   2) 建运行时目录 Deploy/data/results
#   3) 给 start.sh 加执行权限
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p Deploy/data/results

if [ ! -f Deploy/.env ]; then
  cp Deploy/codespace.env.example Deploy/.env
  SECRET="$(python3 -c 'import secrets;print(secrets.token_hex(24))')"
  python3 - "$SECRET" <<'PY'
import sys
from pathlib import Path
p = Path("Deploy/.env")
p.write_text(p.read_text(encoding="utf-8").replace("change-me", sys.argv[1]), encoding="utf-8")
PY
  echo "[setup] 已生成 Deploy/.env（VLM 走本地 Ollama：http://ollama:11434/v1，无需 API Key）"
else
  echo "[setup] Deploy/.env 已存在，跳过"
fi

chmod +x .devcontainer/start.sh 2>/dev/null || true
echo "[setup] 就绪。下一步在终端运行：  bash .devcontainer/start.sh"
