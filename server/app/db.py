import os
import ssl
from pathlib import Path

import asyncpg

SCHEMA = (Path(__file__).parent / "schema.sql").read_text()


def database_url() -> str:
    raw = os.environ.get("DATABASE_URL", "").strip()
    if not raw:
        raise RuntimeError("DATABASE_URL nije postavljen.")
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://") :]
    return raw.split("?", 1)[0]


async def create_pool() -> asyncpg.Pool:
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    pool = await asyncpg.create_pool(
        database_url(),
        ssl=context,
        min_size=1,
        max_size=5,
        command_timeout=60,
    )
    async with pool.acquire() as conn:
        for statement in [part.strip() for part in SCHEMA.split(";") if part.strip()]:
            await conn.execute(statement)
    return pool
