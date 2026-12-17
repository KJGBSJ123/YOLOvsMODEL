"""视觉大模型客户端：OpenAI 兼容的 /chat/completions 多模态接口。

适配的免费 API（任选其一，改 .env 即可）：
    智谱 BigModel   VLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4   VLM_MODEL=glm-4v-flash
    阿里云百炼       VLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1  VLM_MODEL=qwen-vl-plus 等
    硅基流动        VLM_BASE_URL=https://api.siliconflow.cn/v1        VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct 等
    本机 Ollama     VLM_BASE_URL=http://ollama:11434/v1                VLM_MODEL=qwen3-vl:2b-instruct（无需 API Key）

请求体：{"model":..., "messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url": data_url}},{"type":"text","text": prompt}]}], "temperature":0}
（Ollama 的 OpenAI 兼容层同时接受 image_url 为对象或字符串，这里用标准对象形式，二者都通。）
响应体：choices[0].message.content 是 JSON 字符串；个别实现把输出放在 reasoning 字段，做兜底。
"""
from __future__ import annotations

import base64
import time
from pathlib import Path


class VlmApiClient:
    def __init__(self, base_url: str, api_key: str, model: str,
                 image_format: str = "data_url", timeout: float = 90.0,
                 max_tokens: int = 600, temperature: float = 0.0):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model or ""
        self.image_format = image_format or "data_url"
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature

    def configured(self) -> bool:
        # 本地 Ollama 不需要 API Key，所以只要 base_url 和 model 有值就算已配置
        return bool(self.base_url and self.model)

    def _image_url(self, image_path: Path) -> str:
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        if self.image_format == "base64":
            return b64                       # 部分厂商（如早期 GLM-4V）要求裸 base64
        return f"data:image/jpeg;base64,{b64}"

    def count_items(self, image_path: Path | str, prompt: str) -> tuple[str, float, str | None]:
        """调用 VLM 清点，返回 (原始输出文本, 耗时ms, 错误信息或 None)。

        任何网络/接口错误都不抛异常，而是返回 error 字符串，由上层把结果标成
        「VLM 失败」继续展示 YOLO 结果（Web 任务不因大模型不可用而整单失败）。
        """
        if not self.configured():
            return "", 0.0, "VLM 未配置：请设置 VLM_BASE_URL / VLM_MODEL（本地 Ollama 无需 VLM_API_KEY）"
        try:
            import requests
        except ImportError as exc:  # pragma: no cover
            return "", 0.0, f"缺少 requests：{exc}"

        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": self._image_url(image_path)}},
                    {"type": "text", "text": prompt},
                ],
            }],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        t0 = time.time()
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            latency_ms = (time.time() - t0) * 1000.0
            if r.status_code >= 400:
                return "", latency_ms, f"VLM API {r.status_code}: {r.text[:300]}"
            data = r.json()
            message = data["choices"][0]["message"]
            content = message.get("content") or ""
            if isinstance(content, list):     # 少数实现返回内容块列表
                content = "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
            if not str(content).strip():      # 兜底：思考型模型可能把输出放在 reasoning 字段
                content = message.get("reasoning_content") or message.get("reasoning") or ""
            return str(content), latency_ms, None
        except Exception as exc:  # noqa: BLE001
            return "", (time.time() - t0) * 1000.0, f"VLM 请求失败：{type(exc).__name__}: {exc}"
