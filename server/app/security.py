import hashlib
import os
import secrets
import time
import uuid

import bcrypt
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def now() -> float:
    return time.time()


def new_id() -> str:
    return str(uuid.uuid4())


def normalize_email(value: str) -> str:
    return value.strip().lower()


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode()


def check_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), hashed.encode())
    except ValueError:
        return False


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def token() -> str:
    return secrets.token_urlsafe(32)


async def master_key(conn) -> bytes:
    row = await conn.fetchrow("SELECT value FROM app_secrets WHERE id = 'master'")
    if row:
        return bytes(row["value"])
    raw = AESGCM.generate_key(bit_length=256)
    await conn.execute("INSERT INTO app_secrets (id, value) VALUES ('master', $1)", raw)
    return raw


def seal(key: bytes, text: str) -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, text.encode(), None)


def open_secret(key: bytes, blob: bytes | None) -> str | None:
    if not blob or len(blob) < 13:
        return None
    nonce, cipher = bytes(blob[:12]), bytes(blob[12:])
    try:
        return AESGCM(key).decrypt(nonce, cipher, None).decode()
    except Exception:
        return None
