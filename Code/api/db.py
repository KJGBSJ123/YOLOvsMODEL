"""SQLAlchemy 模型与 SQLite 会话（数据存放在 DATA_DIR/app.db，容器里挂到 /data 卷）。

表：
    users  用户（用户名、加盐哈希密码）
    tasks  一次「对比任务」：图片、参数、状态、结果 JSON、生成的结果图文件名
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from sqlalchemy import (Column, DateTime, Float, ForeignKey, Integer, String, Text,
                        create_engine, event)
from sqlalchemy.orm import declarative_base, sessionmaker

from .config import get_settings

Base = declarative_base()

_ENGINE = None
_SESSION_FACTORY = None


def utcnow() -> dt.datetime:
    return dt.datetime.utcnow()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    password_hash = Column(String(256), nullable=False)
    created_at = Column(DateTime, default=utcnow)


class Task(Base):
    __tablename__ = "tasks"

    id = Column(String(40), primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    source = Column(String(16), default="upload")        # upload | sample
    filename = Column(String(255), nullable=False)       # 展示用文件名
    image_path = Column(String(600), nullable=False)     # 服务器上的实际图片路径
    conf = Column(Float, default=0.25)
    prompt_key = Column(String(16), default="coco")      # coco | desk
    status = Column(String(16), default="queued")        # queued | running | done | failed
    error = Column(Text, nullable=True)
    result_json = Column(Text, nullable=True)
    side_image = Column(String(255), nullable=True)
    yolo_image = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=utcnow)
    finished_at = Column(DateTime, nullable=True)


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        s = get_settings()
        s.ensure_dirs()
        url = f"sqlite:///{Path(s.db_path).as_posix()}"
        eng = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30},
                            pool_pre_ping=True)

        @event.listens_for(eng, "connect")
        def _pragma(dbapi_conn, _record):  # noqa: ANN001
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA busy_timeout=30000")
            cur.close()

        _ENGINE = eng
    return _ENGINE


def SessionLocal():
    """返回一个新的 Session（用法：with SessionLocal() as db: ...）。"""
    global _SESSION_FACTORY
    if _SESSION_FACTORY is None:
        _SESSION_FACTORY = sessionmaker(bind=get_engine(), autoflush=False,
                                        autocommit=False, expire_on_commit=False)
    return _SESSION_FACTORY()


def init_db() -> None:
    """建表（幂等）。"""
    Base.metadata.create_all(bind=get_engine())


def reset_engine() -> None:
    """测试用：切换 DATA_DIR 后清空缓存的 engine/session。"""
    global _ENGINE, _SESSION_FACTORY
    if _ENGINE is not None:
        _ENGINE.dispose()
    _ENGINE = None
    _SESSION_FACTORY = None
