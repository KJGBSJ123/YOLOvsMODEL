"""本机 Windows 一键启动（Web 版，无需 Docker / 云服务器 / API Key）。

启动 3 个子进程（Ctrl+C 一起停）：
  1) Code/local_vlm_server.py   本地 Qwen3-VL-2B（GPU，默认端口 18080）——充当「方案二」的 VLM
  2) FastAPI 后端（uvicorn，默认端口 8000；队列 eager 模式，SQLite 在 Deploy/data）
  3) Gradio 前端（默认端口 7860）

用法（在项目根目录，先 conda activate desk-yolo）：
    python Code/local_start.py
    python Code/local_start.py --no-open
    python Code/local_start.py --device cpu --web-port 7861

启动后浏览器打开 http://127.0.0.1:7860，登录 demo / demo123456。
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _pid_on_port(port: int) -> int | None:
    """Windows：用 netstat -ano 找监听该端口的 PID。"""
    try:
        out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, timeout=15,
                             encoding="utf-8", errors="ignore").stdout
    except Exception:  # noqa: BLE001
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0].upper().startswith("TCP") and parts[3].upper() == "LISTENING":
            if parts[1].endswith(f":{port}"):
                try:
                    return int(parts[4])
                except ValueError:
                    continue
    return None


def _proc_name(pid: int) -> str:
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=15,
                             encoding="utf-8", errors="ignore").stdout.strip()
        if out.lower().startswith('"'):
            return out.split('"')[1].lower()
    except Exception:  # noqa: BLE001
        pass
    return ""


def _free_ports(ports: list[tuple[str, int]]) -> bool:
    """端口被占用时：如果是上次残留的 python 进程（本项目的子进程），自动结束它；否则报错。"""
    for name, port in ports:
        if _port_free(port):
            continue
        pid = _pid_on_port(port)
        pname = _proc_name(pid) if pid else ""
        if pid and pname.startswith("python"):
            print(f"[清理] 端口 {port}（{name}）被上次残留的 python 进程占用（PID {pid}），正在结束它…", flush=True)
            try:
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True, timeout=15)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1.0)
        if not _port_free(port):
            print(f"[错误] 端口 {port}（{name}）被占用"
                  + (f"（PID {pid} {pname or '未知进程'}）" if pid else "")
                  + "：请关掉占用它的程序，或用 --web-port/--api-port/--vlm-port 换端口", flush=True)
            return False
    return True


def _wait_url(url: str, timeout: float, label: str) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status < 500:
                    print(f"[ok] {label} 就绪（{time.time() - t0:.0f}s）", flush=True)
                    return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1.0)
    print(f"[错误] 等待 {label} 超时（{timeout:.0f}s），请查看上面的日志", flush=True)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="本机一键启动 Web 版（无需 Docker / 云服务器 / API Key）")
    ap.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    ap.add_argument("--vlm-port", type=int, default=18080)
    ap.add_argument("--api-port", type=int, default=8000)
    ap.add_argument("--web-port", type=int, default=7860)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    if not _free_ports([("VLM", args.vlm_port), ("API", args.api_port), ("Web", args.web_port)]):
        return 1

    env = os.environ.copy()
    env.update({
        "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
        "DATA_DIR": str(ROOT / "Deploy" / "data"),
        "DATASET_DIR": str(ROOT / "Dataset"),
        "PROMPTS_DIR": str(ROOT / "prompts"),
        "YOLO_WEIGHTS": str(ROOT / "Model" / "best.pt"),
        "YOLO_DEVICE": "cuda" if args.device != "cpu" else "cpu",
        "VLM_BASE_URL": f"http://127.0.0.1:{args.vlm_port}/v1",
        "VLM_MODEL": "qwen3-vl-2b-local",
        "VLM_API_KEY": "local",
        "VLM_IMAGE_FORMAT": "data_url",
        "VLM_TIMEOUT": "300",
        "VLM_MAX_TOKENS": "512",
        "QUEUE_MODE": "eager",
        "USE_HUB_KERNELS": "NO",
        "SECRET_KEY": "local-dev-secret",
        "YOLO_CONFIG_DIR": str(ROOT / ".cache" / "ultralytics"),
        "MPLCONFIGDIR": str(ROOT / ".cache" / "matplotlib"),
        "API_BASE": f"http://127.0.0.1:{args.api_port}",
        "PORT": str(args.web_port),
        "HOST": "127.0.0.1",
    })

    procs: list[tuple[str, subprocess.Popen]] = []

    def spawn(name: str, cmd: list[str]) -> subprocess.Popen:
        print(f"[start] {name}：{' '.join(cmd[:3])} ...", flush=True)
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
        procs.append((name, p))
        return p

    code = 0
    try:
        spawn("本地 VLM 服务", [sys.executable, "Code/local_vlm_server.py",
                                "--port", str(args.vlm_port), "--device", args.device,
                                "--max-new-tokens", "512"])
        if not _wait_url(f"http://127.0.0.1:{args.vlm_port}/health", 300, "本地 VLM（Qwen3-VL-2B）"):
            return 1
        spawn("FastAPI 后端", [sys.executable, "-m", "uvicorn", "Code.api.main:app",
                               "--host", "127.0.0.1", "--port", str(args.api_port)])
        if not _wait_url(f"http://127.0.0.1:{args.api_port}/api/health", 90, "FastAPI 后端"):
            return 1
        spawn("Gradio 前端", [sys.executable, "-m", "Code.web.app"])
        if not _wait_url(f"http://127.0.0.1:{args.web_port}/", 90, "Gradio 前端"):
            return 1
        url = f"http://127.0.0.1:{args.web_port}"
        print("\n================ 全部就绪 ================")
        print(f"  浏览器打开：{url}")
        print("  登录账号：demo / demo123456（或点「注册新账号」）")
        print("  示例图：000000366225.jpg（VLM 4 件全对）/ 000000465718.jpg（YOLO 更准）")
        print("  说明：VLM 是本地 Qwen3-VL-2B（GPU，约 3~5 秒/张）；YOLO 也在本机")
        print("  按 Ctrl+C 退出（会自动停掉 3 个子进程）")
        print("==========================================\n", flush=True)
        if not args.no_open:
            try:
                webbrowser.open(url)
            except Exception:  # noqa: BLE001
                pass
        while True:
            time.sleep(2)
            for name, p in procs:
                rc = p.poll()
                if rc is not None:
                    print(f"[退出] {name} 已退出（code={rc}），停止其余服务", flush=True)
                    code = 1
                    return code
    except KeyboardInterrupt:
        print("\n[退出] 收到 Ctrl+C，正在停止所有服务…", flush=True)
        return 0
    finally:
        for name, p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except Exception:  # noqa: BLE001
                    pass
        deadline = time.time() + 8
        for name, p in procs:
            try:
                p.wait(timeout=max(0.1, deadline - time.time()))
            except Exception:  # noqa: BLE001
                try:
                    p.kill()
                except Exception:  # noqa: BLE001
                    pass


if __name__ == "__main__":
    raise SystemExit(main())
