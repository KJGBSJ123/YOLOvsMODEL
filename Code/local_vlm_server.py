"""本地视觉大模型小服务（OpenAI 兼容）：把 Code/compare.py 里的 Qwen3-VL-2B 包成 /v1/chat/completions。

用途：本机 Windows 直跑 Web 版时，作为「方案二」的 VLM 接口被 Code/inference/vlm_api.py 调用，
     不需要云服务器、不需要 API Key（直接复用过第二阶段已下载好的本地 Qwen3-VL-2B 权重，GPU 推理）。

接口：
    GET  /health                 健康检查（模型名 / 设备 / 加载状态）
    GET  /v1/models              模型列表
    POST /v1/chat/completions    messages 里带 image_url 的 data URL + text 提示词

用法：
    python Code/local_vlm_server.py [--port 18080] [--device auto|cuda|cpu] [--max-new-tokens 512]
启动时先加载模型（约 10~20 秒），打印 Ready 后开始服务。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# transformers 5.x 默认会去 HF Hub 拉 hub kernels（liger-kernels），本机没装 triton 会报错；
# 第二阶段跑对比时就是靠这个开关关掉的（见 docs/03）。必须在加载模型前设置。
os.environ.setdefault("USE_HUB_KERNELS", "NO")

MODEL_NAME = "qwen3-vl-2b-local"
_CLIENT = None
_LOCK = threading.Lock()
INFO = {"model": "Qwen3-VL-2B-Instruct", "device": "?", "loaded": False}


def _decode_image(url_or_b64: str) -> bytes:
    s = url_or_b64.strip()
    if s.startswith("data:"):
        s = s.split(",", 1)[1] if "," in s else ""
    return base64.b64decode(s, validate=False)


def _extract(req: dict) -> tuple[bytes | None, str]:
    image_bytes: bytes | None = None
    prompt_parts: list[str] = []
    for msg in req.get("messages", []) or []:
        content = msg.get("content")
        if isinstance(content, str):
            prompt_parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    prompt_parts.append(str(part.get("text", "")))
                elif part.get("type") == "image_url":
                    iu = part.get("image_url")
                    url = iu.get("url") if isinstance(iu, dict) else iu
                    if isinstance(url, str) and url:
                        image_bytes = _decode_image(url)
    return image_bytes, "\n".join(p for p in prompt_parts if p).strip()


class Handler(BaseHTTPRequestHandler):
    server_version = "LocalVLM/1.0"

    # ---------- 工具 ----------
    def _json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    # ---------- GET ----------
    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/api/health"):
            self._json(200, {"status": "ok", **INFO})
        elif path in ("/v1/models", "/models"):
            self._json(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]})
        else:
            self._json(404, {"error": {"message": f"not found: {path}"}})

    # ---------- POST ----------
    def do_POST(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path != "/v1/chat/completions":
            self._json(404, {"error": {"message": f"not found: {path}"}})
            return
        try:
            n = int(self.headers.get("Content-Length", "0") or "0")
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            image_bytes, prompt = _extract(req)
            if not image_bytes:
                self._json(400, {"error": {"message": "messages 里没有找到 image_url 图片"}})
                return
            if not prompt:
                prompt = "Count the objects in this image. Output JSON only."
            max_tokens = int(req.get("max_tokens") or 512)
            suffix = ".png" if image_bytes[:4] == b"\x89PNG" else ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                f.write(image_bytes)
                tmp = f.name
            try:
                with _LOCK:
                    raw, secs = _CLIENT.count_items(Path(tmp), prompt, max_new_tokens=max_tokens)
            finally:
                try:
                    Path(tmp).unlink(missing_ok=True)
                except OSError:
                    pass
            print(f"[vlm] 生成完成 {secs:.1f}s，输出 {len(raw)} 字符", flush=True)
            self._json(200, {
                "id": "chatcmpl-local", "object": "chat.completion",
                "created": int(time.time()), "model": req.get("model", MODEL_NAME),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": raw},
                             "finish_reason": "stop"}],
            })
        except Exception as exc:  # noqa: BLE001
            print(f"[vlm] 请求失败：{type(exc).__name__}: {exc}", flush=True)
            self._json(500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})

    def log_message(self, fmt, *args):  # 安静一点，只留打印的 [vlm]
        return


def main() -> int:
    ap = argparse.ArgumentParser(description="本地 Qwen3-VL-2B 的 OpenAI 兼容小服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    global _CLIENT
    from Code.compare import VLMClient

    device = None
    if args.device != "auto":
        device = "cuda" if args.device == "cuda" else "cpu"
    t0 = time.time()
    print("[vlm] 加载本地 Qwen3-VL-2B（首次约 10~20 秒）...", flush=True)
    _CLIENT = VLMClient(device=device, max_new_tokens=args.max_new_tokens)
    try:
        import torch
        INFO["device"] = "cuda" if torch.cuda.is_available() and _CLIENT.device.startswith("cuda") else "cpu"
    except Exception:  # noqa: BLE001
        INFO["device"] = str(getattr(_CLIENT, "device", "?"))
    INFO["loaded"] = True
    print(f"[vlm] 加载完成（{time.time() - t0:.1f}s，device={INFO['device']}）", flush=True)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[vlm] Ready: http://{args.host}:{args.port}/v1  （模型 {MODEL_NAME}；OpenAI 兼容；无需 API Key）", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("[vlm] 停止", flush=True)
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
