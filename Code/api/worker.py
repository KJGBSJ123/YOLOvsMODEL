"""RQ worker 入口：python -m Code.api.worker

在 docker-compose 中作为独立容器运行，消费 Redis 的 compare 队列，
和 API 进程共享 SQLite（WAL 模式）与 /data 卷。
"""
from __future__ import annotations


def main() -> None:
    from redis import Redis
    from rq import Queue, Worker

    from .config import get_settings

    settings = get_settings()
    settings.ensure_dirs()
    conn = Redis.from_url(settings.redis_url)
    queue = Queue("compare", connection=conn)
    print(f"[worker] listening on {settings.redis_url}, queue=compare", flush=True)
    worker = Worker([queue], connection=conn)
    worker.work(with_scheduler=False)


if __name__ == "__main__":
    main()
