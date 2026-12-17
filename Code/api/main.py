"""FastAPI 后端（三阶段）：JWT 登录 + 任务提交/查询 + SQLAlchemy 入库 + Redis/RQ 异步队列。

接口一览：
    GET  /api/health                健康检查（依赖/模型/队列是否就绪）
    POST /api/auth/register         注册（返回 JWT）
    POST /api/auth/login            登录（返回 JWT）
    GET  /api/me                    当前用户
    GET  /api/samples               数据集示例图片列表（val 集）
    POST /api/compare               提交对比任务（上传图片或选示例）→ task_id
    GET  /api/tasks/{task_id}       查询任务状态与结果
    GET  /api/tasks                 当前用户最近 20 条历史
    GET  /media/{file}              结果图（本地无 nginx 时；线上由 nginx 直接静态服务）
    GET  /api/docs                  Swagger 交互式接口文档
"""
from __future__ import annotations

import json
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import (Depends, FastAPI, File, Form, HTTPException, UploadFile, status)
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import desc

from . import auth
from .config import PROMPT_FILES, get_settings
from .db import SessionLocal, Task, User, init_db, utcnow
from .tasks import enqueue_task

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# 启动：建表 + 创建演示账号
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    auth.seed_demo_user()
    s = get_settings()
    print(f"[api] data_dir={s.data_dir} | yolo={s.yolo_weights} | vlm={s.vlm_model}@{s.vlm_base_url}"
          f" | queue={s.queue_mode} | vlm_configured={bool(s.vlm_api_key)}", flush=True)
    yield


app = FastAPI(
    title="YOLOvsMODEL API · 第三阶段（YOLOv8 + 视觉大模型 双方案对比）",
    version="1.0.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    redoc_url=None,
    lifespan=lifespan,
)

_settings = get_settings()
_settings.ensure_dirs()
# 本地开发（不经 nginx）时也能直接访问结果图；线上 nginx 的 /media/ 会直接读同一个目录
app.mount("/media", StaticFiles(directory=str(_settings.results_dir)), name="media")


# ---------------------------------------------------------------------------
# Pydantic 模型
# ---------------------------------------------------------------------------
class AuthIn(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=6, max_length=64)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str


class CompareOut(BaseModel):
    task_id: str
    status: str
    queue_mode: str


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _iso(dt) -> str | None:  # noqa: ANN001
    return (dt.isoformat() + "Z") if dt is not None else None


def _task_public(task: Task, with_result: bool = True) -> dict:
    out = {
        "id": task.id,
        "status": task.status,
        "source": task.source,
        "filename": task.filename,
        "conf": task.conf,
        "prompt": task.prompt_key,
        "created_at": _iso(task.created_at),
        "finished_at": _iso(task.finished_at),
        "error": task.error,
        "side_image": task.side_image,
        "yolo_image": task.yolo_image,
    }
    if with_result and task.result_json:
        try:
            out["result"] = json.loads(task.result_json)
        except Exception:  # noqa: BLE001
            out["result"] = None
    return out


def _validate_username(name: str) -> str:
    name = name.strip()
    if not re.fullmatch(r"[A-Za-z0-9_\-\u4e00-\u9fff]{3,32}", name):
        raise HTTPException(status_code=422, detail="用户名只能是 3~32 位字母/数字/下划线/中文")
    return name


# ---------------------------------------------------------------------------
# 基础接口
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {"service": "YOLOvsMODEL API (stage 3)", "docs": "/api/docs",
            "health": "/api/health"}


@app.get("/api/health")
def health():
    s = get_settings()
    return {
        "status": "ok",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "yolo_weights_exists": Path(s.yolo_weights).exists(),
        "vlm_configured": bool(s.vlm_api_key and s.vlm_model and s.vlm_base_url),
        "vlm_model": s.vlm_model,
        "queue_mode": s.queue_mode,
        "class_count": len(s.class_names),
        "data_dir": str(s.data_dir),
    }


# ---------------------------------------------------------------------------
# 认证（JWT）
# ---------------------------------------------------------------------------
@app.post("/api/auth/register", response_model=TokenOut)
def register(body: AuthIn):
    username = _validate_username(body.username)
    with SessionLocal() as db:
        if db.query(User).filter(User.username == username).first() is not None:
            raise HTTPException(status_code=409, detail="用户名已存在，请直接登录")
        db.add(User(username=username, password_hash=auth.hash_password(body.password)))
        db.commit()
    return TokenOut(access_token=auth.create_token(username), username=username)


@app.post("/api/auth/login", response_model=TokenOut)
def login(body: AuthIn):
    username = body.username.strip()
    with SessionLocal() as db:
        user = db.query(User).filter(User.username == username).first()
    if user is None or not auth.verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    return TokenOut(access_token=auth.create_token(user.username), username=user.username)


@app.get("/api/me")
def me(user: User = Depends(auth.get_current_user)):
    return {"id": user.id, "username": user.username, "created_at": _iso(user.created_at)}


# ---------------------------------------------------------------------------
# 示例图片
# ---------------------------------------------------------------------------
@app.get("/api/samples")
def samples():
    s = get_settings()
    names = sorted(p.name for p in Path(s.samples_dir).glob("*.jpg")) if Path(s.samples_dir).is_dir() else []
    return {"samples": names, "total": len(names)}


# ---------------------------------------------------------------------------
# 提交对比任务
# ---------------------------------------------------------------------------
@app.post("/api/compare", response_model=CompareOut)
async def create_compare(
    sample: str | None = Form(default=None),
    conf: float = Form(default=0.25),
    prompt: str = Form(default="coco"),
    file: UploadFile | None = File(default=None),
    user: User = Depends(auth.get_current_user),
):
    s = get_settings()
    if prompt not in PROMPT_FILES:
        raise HTTPException(status_code=422, detail=f"prompt 只能是 {'/'.join(PROMPT_FILES)}")
    conf = max(0.05, min(0.95, float(conf)))
    task_id = uuid.uuid4().hex[:16]

    if sample:
        name = Path(sample).name
        src = Path(s.samples_dir) / name
        if not src.is_file():
            raise HTTPException(status_code=400, detail=f"示例图片不存在：{name}")
        image_path = src
        filename = name
        source = "sample"
    elif file is not None:
        ext = Path(file.filename or "upload.jpg").suffix.lower()
        if ext not in ALLOWED_EXTS:
            raise HTTPException(status_code=400, detail=f"不支持的图片格式 {ext}，仅支持 {sorted(ALLOWED_EXTS)}")
        data = await file.read()
        if len(data) > s.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"图片过大（限制 {s.max_upload_mb} MB）")
        if not data:
            raise HTTPException(status_code=400, detail="上传的文件是空的")
        # 存成 "{task_id}_{原文件名stem}{ext}"：保留原 stem，这样上传的是数据集图片时也能按 stem 找到 GT 标注
        src_stem = Path(file.filename or "upload").stem
        safe_stem = re.sub(r"[\\/:*?\"<>|\s]+", "_", src_stem)[:60] or "upload"
        dst = s.uploads_dir / f"{task_id}_{safe_stem}{ext}"
        dst.write_bytes(data)
        # 校验确实是图片
        try:
            from PIL import Image
            with Image.open(dst) as im:
                im.verify()
        except Exception:  # noqa: BLE001
            dst.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="上传的文件不是有效图片")
        image_path = dst
        filename = re.sub(r"[\\/:*?\"<>|\s]+", "_", Path(file.filename or f"{task_id}{ext}").name)[:120]
        source = "upload"
    else:
        raise HTTPException(status_code=400, detail="请提供 file（上传图片）或 sample（示例图片名）之一")

    with SessionLocal() as db:
        db.add(Task(id=task_id, user_id=user.id, source=source, filename=filename,
                    image_path=str(image_path), conf=conf, prompt_key=prompt))
        db.commit()

    try:
        mode = enqueue_task(task_id)
    except Exception as exc:  # noqa: BLE001
        with SessionLocal() as db:
            task = db.get(Task, task_id)
            if task is not None:
                task.status = "failed"
                task.error = f"入队失败：{exc}"
                task.finished_at = utcnow()
                db.commit()
        raise HTTPException(status_code=503, detail=f"任务入队失败：{exc}")

    return CompareOut(task_id=task_id, status="queued", queue_mode=mode)


# ---------------------------------------------------------------------------
# 查询任务
# ---------------------------------------------------------------------------
@app.get("/api/tasks")
def list_tasks(user: User = Depends(auth.get_current_user)):
    with SessionLocal() as db:
        rows = (db.query(Task).filter(Task.user_id == user.id)
                .order_by(desc(Task.created_at)).limit(20).all())
    items = []
    for t in rows:
        item = _task_public(t, with_result=False)
        if t.result_json:
            try:
                r = json.loads(t.result_json)
                item["summary"] = {"gt_total": r["gt"]["total"], "yolo_total": r["yolo"]["total"],
                                   "vlm_total": r["vlm"]["total"]}
            except Exception:  # noqa: BLE001
                item["summary"] = None
        items.append(item)
    return {"tasks": items}


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str, user: User = Depends(auth.get_current_user)):
    with SessionLocal() as db:
        task = db.get(Task, task_id)
    if task is None or task.user_id != user.id:
        raise HTTPException(status_code=404, detail="任务不存在")
    return _task_public(task)


if __name__ == "__main__":  # pragma: no cover
    import uvicorn
    uvicorn.run("Code.api.main:app", host="0.0.0.0", port=8000, reload=False)
