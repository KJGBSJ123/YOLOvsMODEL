"""任务执行与入队：RQ（Redis）或后台线程（eager，本地开发/无 Redis 时）。

- `solve_task(task_id)`：真正干活的函数（RQ worker 调用 / eager 线程调用）
- `enqueue_task(task_id)`：把任务放进队列，返回实际模式（"rq" | "eager"）
"""
from __future__ import annotations

import json
import threading
import traceback

from Code.inference import pipeline as inference_pipeline

from .config import get_settings
from .db import SessionLocal, Task, utcnow


def _now_iso() -> str:
    return utcnow().isoformat() + "Z"


def solve_task(task_id: str) -> None:
    """执行一次对比任务并把结果写回数据库。"""
    settings = get_settings()
    with SessionLocal() as db:
        task = db.get(Task, task_id)
        if task is None:
            print(f"[jobs] 任务不存在：{task_id}")
            return
        task.status = "running"
        task.error = None
        image_path = task.image_path
        conf = float(task.conf)
        prompt_key = task.prompt_key
        db.commit()

    try:
        prompt_text = settings.prompt_text(prompt_key)
        result = inference_pipeline.run_compare(
            image_path=image_path, task_id=task_id, conf=conf, prompt_text=prompt_text,
            prompt_key=prompt_key, class_names=settings.class_names, settings=settings)
        with SessionLocal() as db:
            task = db.get(Task, task_id)
            task.status = "done"
            task.result_json = json.dumps(result, ensure_ascii=False)
            task.side_image = result.get("side_image")
            task.yolo_image = result.get("yolo_image")
            task.finished_at = utcnow()
            db.commit()
        print(f"[jobs] 任务完成 {task_id} -> yolo={result['yolo']['total']} vlm={result['vlm']['total']}")
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        print(f"[jobs] 任务失败 {task_id}: {err}\n{traceback.format_exc()}")
        with SessionLocal() as db:
            task = db.get(Task, task_id)
            if task is not None:
                task.status = "failed"
                task.error = err[:2000]
                task.finished_at = utcnow()
                db.commit()


def enqueue_task(task_id: str) -> str:
    """入队。QUEUE_MODE = rq 时强制走 Redis/RQ；auto 时 Redis 不可用则退化为后台线程。"""
    settings = get_settings()
    mode = settings.queue_mode
    if mode in ("rq", "auto"):
        try:
            from redis import Redis
            from rq import Queue
            conn = Redis.from_url(settings.redis_url, socket_connect_timeout=3, socket_timeout=3)
            conn.ping()
            Queue("compare", connection=conn).enqueue(solve_task, task_id, job_timeout=600)
            return "rq"
        except Exception as exc:  # noqa: BLE001
            if mode == "rq":
                raise RuntimeError(f"消息队列不可用（检查 REDIS_URL / redis 服务）：{exc}") from exc
            print(f"[jobs] Redis 不可用，改用后台线程处理：{exc}")
    threading.Thread(target=solve_task, args=(task_id,), daemon=True, name=f"task-{task_id}").start()
    return "eager"
