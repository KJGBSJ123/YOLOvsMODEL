"""视觉大模型客户端：OpenAI 兼容的 /chat/completions 多模态接口。

适配的免费 API（任选其一，改 .env 即可）：
    智谱 BigModel   VLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4   VLM_MODEL=glm-4v-flash
    阿里云百炼       VLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1  VLM_MODEL=qwen-vl-plus 等
    硅基流动        VLM_BASE_URL=https://api.siliconflow.cn/v1        VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct 等

请求体：{"model":..., "messages":[{"role":"user","content":[{"type":"text",...},{"type":"image_url","image_url":{"url": data_url}}]}], "temperature":0}
响应体：choices[0].message.content 是 JSON 字符串。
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
        return bool(self.base_url and self.api_key and self.model)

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
            return "", 0.0, "VLM 未配置：请设置 VLM_BASE_URL / VLM_API_KEY / VLM_MODEL"
        try:
            import requests
        except ImportError as exc:  # pragma: no cover
            return "", 0.0, f"缺少 requests：{exc}"

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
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
            content = data["choices"][0]["message"].get("content", "")
            if isinstance(content, list):     # 少数实现返回内容块列表
                content = "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
            return str(content), latency_ms, None
        except Exception as exc:  # noqa: BLE001
            return "", (time.time() - t0) * 1000.0, f"VLM 请求失败：{type(exc).__name__}: {exc}"
