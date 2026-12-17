"""JWT 身份认证：密码用 PBKDF2-SHA256 加盐哈希，登录成功后签发 HS256 JWT。"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import secrets

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import get_settings
from .db import SessionLocal, User

_ITERATIONS = 120_000
ALGORITHM = "HS256"
_bearer = HTTPBearer(auto_error=False)


# ---------------------------------------------------------------------------
# 密码哈希
# ---------------------------------------------------------------------------
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), _ITERATIONS)
    return f"pbkdf2_sha256${_ITERATIONS}${salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iterations, salt, digest = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                                 bytes.fromhex(salt), int(iterations))
        return hmac.compare_digest(dk.hex(), digest)
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# JWT
# ---------------------------------------------------------------------------
def create_token(username: str) -> str:
    s = get_settings()
    now = dt.datetime.now(dt.timezone.utc)
    payload = {"sub": username, "iat": now, "exp": now + dt.timedelta(hours=s.token_expire_hours)}
    return jwt.encode(payload, s.secret_key, algorithm=ALGORITHM)


def decode_token(token: str) -> str | None:
    s = get_settings()
    try:
        payload = jwt.decode(token, s.secret_key, algorithms=[ALGORITHM])
        return str(payload.get("sub") or "") or None
    except jwt.PyJWTError:
        return None


# ---------------------------------------------------------------------------
# FastAPI 依赖
# ---------------------------------------------------------------------------
def get_current_user(cred: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> User:
    if cred is None or not cred.credentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="未登录：请在请求头带 Authorization: Bearer <token>",
                            headers={"WWW-Authenticate": "Bearer"})
    username = decode_token(cred.credentials)
    if not username:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="token 无效或已过期，请重新登录",
                            headers={"WWW-Authenticate": "Bearer"})
    with SessionLocal() as db:
        user = db.query(User).filter(User.username == username).first()
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="用户不存在",
                            headers={"WWW-Authenticate": "Bearer"})
    return user


def seed_demo_user() -> None:
    """首次启动时创建一个演示账号（用户名/密码来自 .env 的 DEMO_USER / DEMO_PASSWORD）。"""
    s = get_settings()
    if not s.demo_user or not s.demo_password:
        return
    with SessionLocal() as db:
        if db.query(User).filter(User.username == s.demo_user).first() is None:
            db.add(User(username=s.demo_user, password_hash=hash_password(s.demo_password)))
            db.commit()
