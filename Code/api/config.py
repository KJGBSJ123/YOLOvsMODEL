"""配置：全部来自环境变量（.env），本地开发有合理默认值。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from Code.inference.common import load_class_names

ROOT = Path(__file__).resolve().parents[2]
PROMPT_FILES = {
    "coco": "count_items_coco.txt",   # 评测版：场景无关（数据集示例图用）
    "desk": "count_items.txt",        # 桌面版：只统计桌面物品（真实桌面照片用）
}


def _env(name: str, default: str = "") -> str:
    v = os.environ.get(name)
    if v is None or str(v).strip() == "":
        return default
    return str(v).strip()


@dataclass
class Settings:
    data_dir: Path
    dataset_dir: Path
    prompts_dir: Path
    yolo_weights: Path
    yolo_device: str
    yolo_imgsz: int
    yolo_conf: float
    vlm_base_url: str
    vlm_api_key: str
    vlm_model: str
    vlm_image_format: str
    vlm_timeout: float
    vlm_max_tokens: int
    secret_key: str
    token_expire_hours: int
    demo_user: str
    demo_password: str
    queue_mode: str          # auto | eager | rq
    redis_url: str
    max_upload_mb: int
    class_names: list[str] = field(default_factory=list)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"

    @property
    def samples_dir(self) -> Path:
        return self.dataset_dir / "images" / "val"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def prompt_text(self, key: str) -> str:
        fname = PROMPT_FILES.get(key, PROMPT_FILES["coco"])
        p = self.prompts_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"找不到提示词文件：{p}")
        return p.read_text(encoding="utf-8")


def _build() -> Settings:
    data_dir = Path(_env("DATA_DIR", str(ROOT / "Deploy" / "data"))).expanduser()
    dataset_dir = Path(_env("DATASET_DIR", str(ROOT / "Dataset"))).expanduser()
    prompts_dir = Path(_env("PROMPTS_DIR", str(ROOT / "prompts"))).expanduser()
    yolo_weights = Path(_env("YOLO_WEIGHTS", str(ROOT / "Model" / "best.pt"))).expanduser()
    s = Settings(
        data_dir=data_dir,
        dataset_dir=dataset_dir,
        prompts_dir=prompts_dir,
        yolo_weights=yolo_weights,
        yolo_device=_env("YOLO_DEVICE", ""),
        yolo_imgsz=int(_env("YOLO_IMGSZ", "640")),
        yolo_conf=float(_env("YOLO_CONF", "0.25")),
        vlm_base_url=_env("VLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
        vlm_api_key=_env("VLM_API_KEY", ""),
        vlm_model=_env("VLM_MODEL", "glm-4v-flash"),
        vlm_image_format=_env("VLM_IMAGE_FORMAT", "data_url"),
        vlm_timeout=float(_env("VLM_TIMEOUT", "90")),
        vlm_max_tokens=int(_env("VLM_MAX_TOKENS", "600")),
        secret_key=_env("SECRET_KEY", "dev-secret-change-me"),
        token_expire_hours=int(_env("TOKEN_EXPIRE_HOURS", "12")),
        demo_user=_env("DEMO_USER", "demo"),
        demo_password=_env("DEMO_PASSWORD", "demo123456"),
        queue_mode=_env("QUEUE_MODE", "auto").lower(),
        redis_url=_env("REDIS_URL", "redis://redis:6379/0"),
        max_upload_mb=int(_env("MAX_UPLOAD_MB", "20")),
    )
    s.class_names = load_class_names(dataset_dir / "data.yaml")
    return s


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return _build()
