import base64
import gzip
import hmac
import json
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app import security
from app.db import create_pool

XAI = "https://api.x.ai/v1/responses"
TOOLS = {"file_search", "web_search", "x_search", "code_interpreter"}
ACCENTS = {"teal", "ink", "live", "working", "waiting"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pool = await create_pool()
    yield
    await app.state.pool.close()


app = FastAPI(title="Yosh API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def fail(status: int, detail: str):
    raise HTTPException(status_code=status, detail=detail)


async def viewer(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.lower().startswith("bearer "):
        fail(401, "Prijava je potrebna.")
    token = authorization.split(" ", 1)[1].strip()
    digest = security.sha256_hex(token)
    async with app.state.pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT s.user_id, s.company_id, s.expires_at, u.name, u.email, u.role, c.name AS company_name
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            JOIN companies c ON c.id = s.company_id
            WHERE s.token_hash = $1
            """,
            digest,
        )
    if not row or row["expires_at"] < security.now():
        fail(401, "Sesija je istekla.")
    return {
        "userId": row["user_id"],
        "companyId": row["company_id"],
        "name": row["name"],
        "email": row["email"],
        "role": row["role"],
        "companyName": row["company_name"],
        "isAdmin": row["role"] == "ADMIN",
    }


def admin(person: dict):
    if not person["isAdmin"]:
        fail(404, "Nije pronađeno.")


class BootstrapBody(BaseModel):
    companyName: str
    name: str
    email: str
    password: str


class SessionBody(BaseModel):
    email: str
    password: str


class AgentBody(BaseModel):
    name: str
    about: str = ""
    systemPrompt: str = ""
    model: str
    tools: list[str] = []
    visibility: str = "PRIVATE"
    useCollection: bool = True
    reportsToId: str | None = None
    persona: str = ""
    accent: str = "teal"


class ChatBody(BaseModel):
    text: str
    agentIds: list[str]
    visibility: str = "PRIVATE"
    conversationId: str | None = None


class CompanyBody(BaseModel):
    name: str
    prompt: str = ""
    theme: str | None = None
    language: str | None = None


class KeyBody(BaseModel):
    key: str


class InviteBody(BaseModel):
    email: str


class RegisterBody(BaseModel):
    token: str
    name: str
    password: str


class EmployeeBody(BaseModel):
    name: str
    email: str
    password: str


class TaskBody(BaseModel):
    title: str
    detail: str = ""
    agentId: str
    dependsOnId: str | None = None


class DependencyBody(BaseModel):
    dependsOnId: str | None = None


class ConversationBody(BaseModel):
    title: str
    visibility: str


class ScheduleBody(BaseModel):
    agentId: str
    title: str = ""
    prompt: str
    weekdays: int
    minuteOfDay: int
    enabled: bool = True


class ModelBody(BaseModel):
    models: list[dict]


class MCPBody(BaseModel):
    agentId: str | None = None
    servers: list[dict]


@app.get("/")
async def root():
    return {"ok": True, "service": "yosh-api"}


@app.get("/health")
async def health():
    async with app.state.pool.acquire() as conn:
        await conn.fetchval("SELECT 1")
    return {"ok": True, "service": "yosh-api"}


def _import_token_ok(authorization: str | None) -> bool:
    expected = os.environ.get("IMPORT_TOKEN", "").strip()
    if not expected or not authorization or not authorization.lower().startswith("bearer "):
        return False
    supplied = authorization.split(" ", 1)[1].strip()
    return hmac.compare_digest(supplied, expected)


def _b64(value):
    if not value:
        return None
    return base64.b64decode(value)


@app.post("/v1/import")
async def import_local(request: Request, authorization: str | None = Header(default=None)):
    """One-shot copy of the Mac database. Refuses to exist unless IMPORT_TOKEN is set."""
    if not _import_token_ok(authorization):
        fail(404, "Nije pronađeno.")
    raw = await request.body()
    if len(raw) > 40_000_000:
        fail(413, "Prenos je prevelik.")
    if request.headers.get("content-encoding", "").lower() == "gzip":
        raw = gzip.decompress(raw)
    data = json.loads(raw)
    async with app.state.pool.acquire() as conn:
        async with conn.transaction():
            for table in (
                "citations",
                "messages",
                "conversation_participants",
                "conversations",
                "documents",
                "tasks",
                "usage_records",
                "agent_schedules",
                "mcp_servers",
                "agents",
                "models",
                "sessions",
                "invitations",
                "users",
                "companies",
            ):
                await conn.execute(f"DELETE FROM {table}")
            for row in data.get("companies", []):
                await conn.execute(
                    """
                    INSERT INTO companies (
                        id, name, slug, default_system_prompt, collection_id, theme, language, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
                    """,
                    row["id"], row["name"], row["slug"], row["default_system_prompt"],
                    row.get("collection_id"), row.get("theme"), row.get("language"), row["created_at"],
                )
            for row in data.get("users", []):
                await conn.execute(
                    """
                    INSERT INTO users (id, company_id, name, email, password_hash, role, created_at)
                    VALUES ($1,$2,$3,$4,$5,$6,$7)
                    """,
                    row["id"], row["company_id"], row["name"], row["email"],
                    row["password_hash"], row["role"], row["created_at"],
                )
            for row in data.get("invitations", []):
                await conn.execute(
                    """
                    INSERT INTO invitations (
                        id, company_id, email, role, token_hash, expires_at, used_at, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
                    """,
                    row["id"], row["company_id"], row["email"], row["role"], row["token_hash"],
                    row["expires_at"], row.get("used_at"), row["created_at"],
                )
            for row in data.get("models", []):
                await conn.execute(
                    """
                    INSERT INTO models (id, company_id, name, label, enabled, is_default, sort_order)
                    VALUES ($1,$2,$3,$4,$5,$6,$7)
                    """,
                    row["id"], row["company_id"], row["name"], row["label"],
                    row["enabled"], row["is_default"], row["sort_order"],
                )
            for row in data.get("agents", []):
                await conn.execute(
                    """
                    INSERT INTO agents (
                        id, company_id, owner_id, name, description, system_prompt, model, tools,
                        visibility, use_collection, reports_to_id, persona, accent, created_at, updated_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)
                    """,
                    row["id"], row["company_id"], row["owner_id"], row["name"], row["description"],
                    row["system_prompt"], row["model"], row["tools"], row["visibility"],
                    row["use_collection"], row.get("reports_to_id"), row.get("persona") or "",
                    row.get("accent") or "teal", row["created_at"], row["updated_at"],
                )
            for row in data.get("conversations", []):
                await conn.execute(
                    """
                    INSERT INTO conversations (
                        id, company_id, owner_id, agent_id, title, visibility, prompt_cache_key,
                        forked_from_id, created_at, updated_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)
                    """,
                    row["id"], row["company_id"], row["owner_id"], row.get("agent_id"), row["title"],
                    row["visibility"], row["prompt_cache_key"], row.get("forked_from_id"),
                    row["created_at"], row["updated_at"],
                )
            for row in data.get("participants", []):
                await conn.execute(
                    """
                    INSERT INTO conversation_participants (conversation_id, company_id, agent_id, position)
                    VALUES ($1,$2,$3,$4)
                    """,
                    row["conversation_id"], row["company_id"], row["agent_id"], row["position"],
                )
            for row in data.get("messages", []):
                await conn.execute(
                    """
                    INSERT INTO messages (id, company_id, conversation_id, role, content, speaker_agent_id, created_at)
                    VALUES ($1,$2,$3,$4,$5,$6,$7)
                    """,
                    row["id"], row["company_id"], row["conversation_id"], row["role"], row["content"],
                    row.get("speaker_agent_id"), row["created_at"],
                )
            for row in data.get("citations", []):
                await conn.execute(
                    """
                    INSERT INTO citations (id, company_id, message_id, title, uri, snippet, position)
                    VALUES ($1,$2,$3,$4,$5,$6,$7)
                    """,
                    row["id"], row["company_id"], row["message_id"], row["title"], row["uri"],
                    row["snippet"], row["position"],
                )
            for row in data.get("documents", []):
                await conn.execute(
                    """
                    INSERT INTO documents (
                        id, company_id, owner_id, title, section, visibility, filename, relative_path,
                        extracted_text, file_data, xai_file_id, sync_status, sync_error, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
                    """,
                    row["id"], row["company_id"], row["owner_id"], row["title"], row["section"],
                    row["visibility"], row["filename"], row["relative_path"], row["extracted_text"],
                    _b64(row.get("file_data")), row.get("xai_file_id"), row["sync_status"],
                    row.get("sync_error"), row["created_at"],
                )
            for row in data.get("tasks", []):
                await conn.execute(
                    """
                    INSERT INTO tasks (
                        id, company_id, agent_id, title, detail, status, depends_on_id, created_at, updated_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
                    """,
                    row["id"], row["company_id"], row["agent_id"], row["title"], row["detail"],
                    row["status"], row.get("depends_on_id"), row["created_at"], row["updated_at"],
                )
            for row in data.get("usage", []):
                await conn.execute(
                    """
                    INSERT INTO usage_records (
                        id, company_id, user_id, agent_id, model, input_tokens, output_tokens,
                        cached_tokens, total_tokens, cost_ticks, mode, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
                    """,
                    row["id"], row["company_id"], row["user_id"], row.get("agent_id"), row["model"],
                    row["input_tokens"], row["output_tokens"], row["cached_tokens"], row["total_tokens"],
                    row["cost_ticks"], row["mode"], row["created_at"],
                )
            for row in data.get("mcp", []):
                await conn.execute(
                    """
                    INSERT INTO mcp_servers (
                        id, company_id, agent_id, label, url, description, allowed_tools, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
                    """,
                    row["id"], row["company_id"], row.get("agent_id"), row["label"], row["url"],
                    row["description"], row["allowed_tools"], row["created_at"],
                )
            for row in data.get("schedules", []):
                await conn.execute(
                    """
                    INSERT INTO agent_schedules (
                        id, company_id, owner_id, agent_id, title, prompt, weekdays, minute_of_day,
                        enabled, last_run_at, last_error, created_at, updated_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)
                    """,
                    row["id"], row["company_id"], row["owner_id"], row["agent_id"], row["title"],
                    row["prompt"], row["weekdays"], row["minute_of_day"], row["enabled"],
                    row.get("last_run_at"), row.get("last_error"), row["created_at"], row["updated_at"],
                )
            counts = {}
            for table in (
                "companies", "users", "agents", "conversations", "messages", "documents", "mcp_servers"
            ):
                counts[table] = await conn.fetchval(f"SELECT count(*) FROM {table}")
    return {"ok": True, "counts": counts}


@app.post("/v1/bootstrap")
async def bootstrap(body: BootstrapBody):
    email = security.normalize_email(body.email)
    if len(body.password) < 8:
        fail(400, "Lozinka mora imati najmanje 8 znakova.")
    if not body.companyName.strip() or not body.name.strip() or "@" not in email:
        fail(400, "Unesite firmu, ime i e-poštu.")
    async with app.state.pool.acquire() as conn:
        count = await conn.fetchval("SELECT COUNT(*) FROM companies")
        if count:
            fail(409, "Firma je već otvorena.")
        company_id = security.new_id()
        user_id = security.new_id()
        stamp = security.now()
        slug = "".join(ch for ch in body.companyName.lower() if ch.isalnum()) or "yosh"
        async with conn.transaction():
            await conn.execute(
                """
                INSERT INTO companies (id, name, slug, default_system_prompt, created_at)
                VALUES ($1, $2, $3, $4, $5)
                """,
                company_id,
                body.companyName.strip(),
                slug,
                "Radiš unutar kompanije. Ne miješaj podatke drugih firmi. Ako nešto ne znaš iz dokumenata, reci to.",
                stamp,
            )
            await conn.execute(
                """
                INSERT INTO users (id, company_id, name, email, password_hash, role, created_at)
                VALUES ($1, $2, $3, $4, $5, 'ADMIN', $6)
                """,
                user_id,
                company_id,
                body.name.strip(),
                email,
                security.hash_password(body.password),
                stamp,
            )
            for index, name in enumerate(["grok-4.7", "grok-4", "grok-3"]):
                await conn.execute(
                    """
                    INSERT INTO models (id, company_id, name, label, enabled, is_default, sort_order)
                    VALUES ($1, $2, $3, $4, 1, $5, $6)
                    """,
                    security.new_id(),
                    company_id,
                    name,
                    name,
                    1 if index == 0 else 0,
                    index,
                )
        opened = await open_session(conn, user_id)
    return opened


async def open_session(conn, user_id: str) -> dict:
    raw = security.token()
    stamp = security.now()
    await conn.execute(
        """
        INSERT INTO sessions (id, user_id, company_id, token_hash, expires_at, created_at)
        VALUES ($1, $2, (SELECT company_id FROM users WHERE id = $2), $3, $4, $5)
        """,
        security.new_id(),
        user_id,
        security.sha256_hex(raw),
        stamp + 30 * 24 * 3600,
        stamp,
    )
    row = await conn.fetchrow(
        """
        SELECT u.id, u.company_id, u.name, u.email, u.role, c.name AS company_name
        FROM users u JOIN companies c ON c.id = u.company_id
        WHERE u.id = $1
        """,
        user_id,
    )
    return {
        "token": raw,
        "user": {
            "userId": row["id"],
            "companyId": row["company_id"],
            "name": row["name"],
            "email": row["email"],
            "role": row["role"],
            "companyName": row["company_name"],
        },
    }


@app.post("/v1/session")
async def login(body: SessionBody):
    email = security.normalize_email(body.email)
    async with app.state.pool.acquire() as conn:
        row = await conn.fetchrow("SELECT id, password_hash FROM users WHERE email = $1", email)
        if not row or not security.check_password(body.password, row["password_hash"]):
            fail(401, "E-pošta ili lozinka nisu tačni.")
        return await open_session(conn, row["id"])


@app.delete("/v1/session")
async def logout(person: dict = Depends(viewer), authorization: str | None = Header(default=None)):
    token = (authorization or "").split(" ", 1)[1].strip()
    async with app.state.pool.acquire() as conn:
        await conn.execute("DELETE FROM sessions WHERE token_hash = $1", security.sha256_hex(token))
    return {"ok": True}


@app.get("/v1/me")
async def me(person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        mode = "live" if await company_api_key(conn, person["companyId"]) else "demo"
    return {**person, "mode": mode}


async def company_api_key(conn, company_id: str) -> str | None:
    row = await conn.fetchrow("SELECT api_key_blob FROM companies WHERE id = $1", company_id)
    if not row:
        return None
    key = await security.master_key(conn)
    return security.open_secret(key, row["api_key_blob"])


def public_agent(row) -> dict:
    try:
        tools = json.loads(row["tools"] or "[]")
    except json.JSONDecodeError:
        tools = []
    return {
        "id": row["id"],
        "companyId": row["company_id"],
        "ownerId": row["owner_id"],
        "ownerName": row["owner_name"],
        "name": row["name"],
        "about": row["description"],
        "systemPrompt": row["system_prompt"],
        "model": row["model"],
        "tools": tools,
        "visibility": row["visibility"],
        "useCollection": bool(row["use_collection"]),
        "reportsToId": row["reports_to_id"],
        "persona": row["persona"] or "",
        "accent": row["accent"] or "teal",
    }


@app.get("/v1/agents")
async def list_agents(person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT a.*, u.name AS owner_name
            FROM agents a JOIN users u ON u.id = a.owner_id
            WHERE a.company_id = $1 AND (a.visibility = 'COMPANY' OR a.owner_id = $2)
            ORDER BY a.name
            """,
            person["companyId"],
            person["userId"],
        )
    return [public_agent(row) for row in rows]


@app.post("/v1/agents")
async def create_agent(body: AgentBody, person: dict = Depends(viewer)):
    return await save_agent(None, body, person)


@app.patch("/v1/agents/{agent_id}")
async def update_agent(agent_id: str, body: AgentBody, person: dict = Depends(viewer)):
    return await save_agent(agent_id, body, person)


async def save_agent(agent_id: str | None, body: AgentBody, person: dict):
    name = body.name.strip()
    if not name:
        fail(400, "Unesite ime agenta.")
    tools = []
    for tool in body.tools:
        if tool in TOOLS and tool not in tools and len(tools) < 4:
            tools.append(tool)
    if not tools:
        fail(400, "Odaberite barem jedan alat ili MCP.")
    visibility = body.visibility if body.visibility in {"PRIVATE", "COMPANY"} else "PRIVATE"
    accent = body.accent if body.accent in ACCENTS else "teal"
    async with app.state.pool.acquire() as conn:
        enabled = await conn.fetchval(
            "SELECT 1 FROM models WHERE company_id = $1 AND name = $2 AND enabled = 1",
            person["companyId"],
            body.model,
        )
        if not enabled:
            fail(400, "Model mora biti uključen u listi kompanije.")
        stamp = security.now()
        if agent_id:
            current = await visible_agent(conn, person, agent_id)
            if current["owner_id"] != person["userId"] and not (person["isAdmin"] and current["visibility"] == "COMPANY"):
                fail(400, "Samo vlasnik ili administrator može mijenjati ovog agenta.")
            await conn.execute(
                """
                UPDATE agents
                SET name = $1, description = $2, system_prompt = $3, model = $4, tools = $5,
                    visibility = $6, use_collection = $7, reports_to_id = $8, persona = $9,
                    accent = $10, updated_at = $11
                WHERE company_id = $12 AND id = $13
                """,
                name,
                body.about.strip(),
                body.systemPrompt,
                body.model,
                json.dumps(tools),
                visibility,
                1 if body.useCollection else 0,
                body.reportsToId,
                body.persona.strip()[:80],
                accent,
                stamp,
                person["companyId"],
                agent_id,
            )
        else:
            agent_id = security.new_id()
            await conn.execute(
                """
                INSERT INTO agents (
                    id, company_id, owner_id, name, description, system_prompt, model, tools,
                    visibility, use_collection, reports_to_id, persona, accent, created_at, updated_at
                ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$14)
                """,
                agent_id,
                person["companyId"],
                person["userId"],
                name,
                body.about.strip(),
                body.systemPrompt,
                body.model,
                json.dumps(tools),
                visibility,
                1 if body.useCollection else 0,
                body.reportsToId,
                body.persona.strip()[:80],
                accent,
                stamp,
            )
        row = await visible_agent(conn, person, agent_id)
    return public_agent(row)


async def visible_agent(conn, person, agent_id: str):
    row = await conn.fetchrow(
        """
        SELECT a.*, u.name AS owner_name
        FROM agents a JOIN users u ON u.id = a.owner_id
        WHERE a.company_id = $1 AND a.id = $2
          AND (a.visibility = 'COMPANY' OR a.owner_id = $3)
        """,
        person["companyId"],
        agent_id,
        person["userId"],
    )
    if not row:
        fail(404, "Nije pronađeno.")
    return row


@app.delete("/v1/agents/{agent_id}")
async def delete_agent(agent_id: str, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        current = await visible_agent(conn, person, agent_id)
        if current["owner_id"] != person["userId"] and not (person["isAdmin"] and current["visibility"] == "COMPANY"):
            fail(400, "Samo vlasnik ili administrator može obrisati ovog agenta.")
        async with conn.transaction():
            await conn.execute(
                "UPDATE agents SET reports_to_id = NULL WHERE company_id = $1 AND reports_to_id = $2",
                person["companyId"],
                agent_id,
            )
            await conn.execute("DELETE FROM tasks WHERE company_id = $1 AND agent_id = $2", person["companyId"], agent_id)
            await conn.execute("DELETE FROM mcp_servers WHERE company_id = $1 AND agent_id = $2", person["companyId"], agent_id)
            await conn.execute("DELETE FROM agent_schedules WHERE company_id = $1 AND agent_id = $2", person["companyId"], agent_id)
            await conn.execute("DELETE FROM agents WHERE company_id = $1 AND id = $2", person["companyId"], agent_id)
    return {"ok": True}


@app.get("/v1/models")
async def list_models(person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT * FROM models WHERE company_id = $1 ORDER BY sort_order",
            person["companyId"],
        )
    return [
        {
            "id": row["id"],
            "name": row["name"],
            "label": row["label"],
            "enabled": bool(row["enabled"]),
            "isDefault": bool(row["is_default"]),
            "sortOrder": row["sort_order"],
        }
        for row in rows
    ]


@app.put("/v1/models")
async def save_models(body: ModelBody, person: dict = Depends(viewer)):
    admin(person)
    async with app.state.pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("DELETE FROM models WHERE company_id = $1", person["companyId"])
            for index, item in enumerate(body.models[:20]):
                await conn.execute(
                    """
                    INSERT INTO models (id, company_id, name, label, enabled, is_default, sort_order)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    """,
                    item.get("id") or security.new_id(),
                    person["companyId"],
                    str(item.get("name", ""))[:64],
                    str(item.get("label") or item.get("name") or "")[:80],
                    1 if item.get("enabled", True) else 0,
                    1 if item.get("isDefault") else 0,
                    index,
                )
    return await list_models(person)


@app.get("/v1/conversations")
async def list_conversations(person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT c.*, u.name AS owner_name,
                   (SELECT content FROM messages m WHERE m.conversation_id = c.id ORDER BY created_at DESC LIMIT 1) AS last_message
            FROM conversations c JOIN users u ON u.id = c.owner_id
            WHERE c.company_id = $1 AND (c.owner_id = $2 OR c.visibility = 'COMPANY')
            ORDER BY c.updated_at DESC
            """,
            person["companyId"],
            person["userId"],
        )
    return [conversation_json(row) for row in rows]


def conversation_json(row) -> dict:
    return {
        "id": row["id"],
        "companyId": row["company_id"],
        "ownerId": row["owner_id"],
        "ownerName": row["owner_name"],
        "agentId": row["agent_id"],
        "title": row["title"],
        "visibility": row["visibility"],
        "promptCacheKey": row["prompt_cache_key"],
        "forkedFromId": row["forked_from_id"],
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
        "lastMessage": row["last_message"] or "",
    }


@app.get("/v1/conversations/{conversation_id}/messages")
async def list_messages(conversation_id: str, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        await visible_conversation(conn, person, conversation_id)
        rows = await conn.fetch(
            """
            SELECT * FROM messages
            WHERE company_id = $1 AND conversation_id = $2
            ORDER BY created_at
            """,
            person["companyId"],
            conversation_id,
        )
    return [
        {
            "id": row["id"],
            "conversationId": row["conversation_id"],
            "role": row["role"],
            "content": row["content"],
            "speakerAgentId": row["speaker_agent_id"],
            "createdAt": row["created_at"],
        }
        for row in rows
    ]


async def visible_conversation(conn, person, conversation_id: str):
    row = await conn.fetchrow(
        """
        SELECT c.*, u.name AS owner_name,
               (SELECT content FROM messages m WHERE m.conversation_id = c.id ORDER BY created_at DESC LIMIT 1) AS last_message
        FROM conversations c JOIN users u ON u.id = c.owner_id
        WHERE c.company_id = $1 AND c.id = $2 AND (c.owner_id = $3 OR c.visibility = 'COMPANY')
        """,
        person["companyId"],
        conversation_id,
        person["userId"],
    )
    if not row:
        fail(404, "Nije pronađeno.")
    return row


@app.patch("/v1/conversations/{conversation_id}")
async def update_conversation(conversation_id: str, body: ConversationBody, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        current = await visible_conversation(conn, person, conversation_id)
        if current["owner_id"] != person["userId"]:
            fail(400, "Tuđi razgovor možete samo čitati.")
        visibility = body.visibility if body.visibility in {"PRIVATE", "COMPANY"} else current["visibility"]
        await conn.execute(
            "UPDATE conversations SET title = $1, visibility = $2, updated_at = $3 WHERE id = $4 AND company_id = $5",
            body.title.strip()[:120] or current["title"],
            visibility,
            security.now(),
            conversation_id,
            person["companyId"],
        )
        row = await visible_conversation(conn, person, conversation_id)
    return conversation_json(row)


@app.delete("/v1/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        current = await visible_conversation(conn, person, conversation_id)
        if current["owner_id"] != person["userId"]:
            fail(400, "Tuđi razgovor možete samo čitati.")
        async with conn.transaction():
            await conn.execute("DELETE FROM messages WHERE company_id = $1 AND conversation_id = $2", person["companyId"], conversation_id)
            await conn.execute("DELETE FROM conversation_participants WHERE company_id = $1 AND conversation_id = $2", person["companyId"], conversation_id)
            await conn.execute("DELETE FROM conversations WHERE company_id = $1 AND id = $2", person["companyId"], conversation_id)
    return {"ok": True}


@app.post("/v1/conversations/{conversation_id}/fork")
async def fork_conversation(conversation_id: str, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        current = await visible_conversation(conn, person, conversation_id)
        new_id = security.new_id()
        stamp = security.now()
        async with conn.transaction():
            await conn.execute(
                """
                INSERT INTO conversations (
                    id, company_id, owner_id, agent_id, title, visibility, prompt_cache_key,
                    forked_from_id, created_at, updated_at
                ) VALUES ($1,$2,$3,$4,$5,'PRIVATE',$6,$7,$8,$8)
                """,
                new_id,
                person["companyId"],
                person["userId"],
                current["agent_id"],
                ("Kopija: " + current["title"])[:120],
                security.new_id(),
                conversation_id,
                stamp,
            )
            parts = await conn.fetch(
                "SELECT agent_id, position FROM conversation_participants WHERE conversation_id = $1 ORDER BY position",
                conversation_id,
            )
            for part in parts:
                await conn.execute(
                    """
                    INSERT INTO conversation_participants (conversation_id, company_id, agent_id, position)
                    VALUES ($1, $2, $3, $4)
                    """,
                    new_id,
                    person["companyId"],
                    part["agent_id"],
                    part["position"],
                )
            messages = await conn.fetch(
                "SELECT role, content, speaker_agent_id, created_at FROM messages WHERE conversation_id = $1 ORDER BY created_at",
                conversation_id,
            )
            for message in messages:
                await conn.execute(
                    """
                    INSERT INTO messages (id, company_id, conversation_id, role, content, speaker_agent_id, created_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    """,
                    security.new_id(),
                    person["companyId"],
                    new_id,
                    message["role"],
                    message["content"],
                    message["speaker_agent_id"],
                    message["created_at"],
                )
        row = await visible_conversation(conn, person, new_id)
    return conversation_json(row)


@app.post("/v1/chat")
async def chat(body: ChatBody, person: dict = Depends(viewer)):
    text = body.text.strip()
    if not text:
        fail(400, "Napišite poruku.")
    if not body.agentIds or len(body.agentIds) > 10:
        fail(400, "U grupi može biti najviše deset agenata.")

    async def stream():
        async with app.state.pool.acquire() as conn:
            agents = []
            for agent_id in body.agentIds:
                agents.append(await visible_agent(conn, person, agent_id))
            conversation_id = body.conversationId
            if conversation_id:
                current = await visible_conversation(conn, person, conversation_id)
                if current["owner_id"] != person["userId"]:
                    yield event("error", {"message": "Tuđi razgovor možete samo čitati. Napravite svoju kopiju."})
                    return
            else:
                conversation_id = security.new_id()
                stamp = security.now()
                title = " ".join(text.split())[:80] or "Novi razgovor"
                visibility = body.visibility if body.visibility in {"PRIVATE", "COMPANY"} else "PRIVATE"
                await conn.execute(
                    """
                    INSERT INTO conversations (
                        id, company_id, owner_id, agent_id, title, visibility, prompt_cache_key, created_at, updated_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$8)
                    """,
                    conversation_id,
                    person["companyId"],
                    person["userId"],
                    agents[0]["id"],
                    title,
                    visibility,
                    security.new_id(),
                    stamp,
                )
                for index, agent in enumerate(agents):
                    await conn.execute(
                        """
                        INSERT INTO conversation_participants (conversation_id, company_id, agent_id, position)
                        VALUES ($1, $2, $3, $4)
                        """,
                        conversation_id,
                        person["companyId"],
                        agent["id"],
                        index,
                    )
            await conn.execute(
                """
                INSERT INTO messages (id, company_id, conversation_id, role, content, created_at)
                VALUES ($1, $2, $3, 'user', $4, $5)
                """,
                security.new_id(),
                person["companyId"],
                conversation_id,
                text,
                security.now(),
            )
            yield event("meta", {"conversationId": conversation_id})
            api_key = await company_api_key(conn, person["companyId"])
            history = await conn.fetch(
                """
                SELECT role, content FROM messages
                WHERE conversation_id = $1 AND role IN ('user', 'assistant')
                ORDER BY created_at DESC LIMIT 40
                """,
                conversation_id,
            )
            payload = [{"role": row["role"], "content": row["content"]} for row in reversed(history)]
            company = await conn.fetchrow("SELECT default_system_prompt, collection_id FROM companies WHERE id = $1", person["companyId"])
            for agent in agents:
                if len(agents) > 1:
                    yield event("speaker", {"name": agent["name"]})
                instructions = (company["default_system_prompt"] or "").strip() + "\n\n" + (agent["system_prompt"] or "")
                reply, usage = await speak(api_key, agent, company["collection_id"], instructions, payload, conversation_id, person["userId"])
                await conn.execute(
                    """
                    INSERT INTO messages (id, company_id, conversation_id, role, content, speaker_agent_id, created_at)
                    VALUES ($1, $2, $3, 'assistant', $4, $5, $6)
                    """,
                    security.new_id(),
                    person["companyId"],
                    conversation_id,
                    reply,
                    agent["id"],
                    security.now(),
                )
                ticks = usage.get("ticks", 0)
                await conn.execute(
                    """
                    INSERT INTO usage_records (
                        id, company_id, user_id, agent_id, model, input_tokens, output_tokens,
                        cached_tokens, total_tokens, cost_ticks, mode, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
                    """,
                    security.new_id(),
                    person["companyId"],
                    person["userId"],
                    agent["id"],
                    agent["model"],
                    usage.get("input", 0),
                    usage.get("output", 0),
                    usage.get("cached", 0),
                    usage.get("total", 0),
                    ticks,
                    "live" if api_key else "demo",
                    security.now(),
                )
                await conn.execute(
                    "UPDATE conversations SET updated_at = $1 WHERE id = $2",
                    security.now(),
                    conversation_id,
                )
                if len(agents) > 1:
                    yield event("turn", {})
            yield event("done", {})

    return StreamingResponse(stream(), media_type="text/event-stream")


def event(name: str, payload: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def speak(api_key, agent, collection_id, instructions, payload, conversation_id, user_id):
    if not api_key:
        text = "Lokalna simulacija. xAI nije pozvan jer ključ nije sačuvan na serveru.\n\n" + payload[-1]["content"][:500]
        return text, {"input": len(payload[-1]["content"]), "output": len(text), "cached": 0, "total": 0, "ticks": len(text) * 15 * 10_000}
    tools = []
    names = json.loads(agent["tools"] or "[]")
    for name in names[:4]:
        if name == "file_search" and agent["use_collection"] and collection_id:
            tools.append({"type": "file_search", "vector_store_ids": [collection_id], "max_num_results": 8})
        elif name == "web_search":
            tools.append({"type": "web_search"})
        elif name == "x_search":
            tools.append({"type": "x_search"})
        elif name == "code_interpreter":
            tools.append({"type": "code_interpreter"})
    body = {
        "model": agent["model"],
        "instructions": instructions.strip(),
        "input": payload,
        "stream": True,
        "stream_options": {"include_usage": True},
        "store": True,
        "prompt_cache_key": conversation_id,
        "safety_identifier": security.sha256_hex(user_id),
    }
    if tools:
        body["tools"] = tools
    text = []
    usage = {"input": 0, "output": 0, "cached": 0, "total": 0, "ticks": 0}
    async with httpx.AsyncClient(timeout=httpx.Timeout(3600, connect=30)) as client:
        async with client.stream("POST", XAI, headers={"Authorization": f"Bearer {api_key}"}, json=body) as response:
            if response.status_code >= 400:
                detail = (await response.aread()).decode()[:400]
                return f"xAI nije prihvatio zahtjev ({response.status_code}). {detail}", usage
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    item = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                kind = item.get("type") or ""
                if kind == "response.output_text.delta":
                    text.append(item.get("delta") or "")
                if kind == "response.completed":
                    info = (item.get("response") or {}).get("usage") or {}
                    usage = {
                        "input": int(info.get("input_tokens") or 0),
                        "output": int(info.get("output_tokens") or 0),
                        "cached": int(((info.get("input_tokens_details") or {}).get("cached_tokens") or 0)),
                        "total": int(info.get("total_tokens") or 0),
                        "ticks": int(info.get("cost_in_usd_ticks") or 0),
                    }
    return "".join(text) or "Model nije vratio tekst.", usage


@app.get("/v1/documents")
async def list_documents(person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT d.id, d.title, d.section, d.visibility, d.filename, d.sync_status, d.sync_error, d.created_at, u.name AS owner_name, d.owner_id
            FROM documents d JOIN users u ON u.id = d.owner_id
            WHERE d.company_id = $1 AND (d.visibility = 'COMPANY' OR d.owner_id = $2)
            ORDER BY d.created_at DESC
            """,
            person["companyId"],
            person["userId"],
        )
    return [
        {
            "id": row["id"],
            "title": row["title"],
            "section": row["section"],
            "visibility": row["visibility"],
            "filename": row["filename"],
            "sync": row["sync_status"],
            "syncError": row["sync_error"],
            "ownerId": row["owner_id"],
            "ownerName": row["owner_name"],
            "createdAt": row["created_at"],
        }
        for row in rows
    ]


@app.post("/v1/documents")
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(""),
    section: str = Form("Opšte"),
    visibility: str = Form("PRIVATE"),
    person: dict = Depends(viewer),
):
    data = await file.read()
    if len(data) > 50 * 1024 * 1024:
        fail(400, "Fajl je veći od 50 MB.")
    filename = file.filename or "dokument.txt"
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext not in {"txt", "md", "csv", "pdf"}:
        fail(400, "Dozvoljeni su txt, md, csv i pdf.")
    if ext == "pdf":
        extracted = pdf_text(data)
    else:
        extracted = data.decode("utf-8", errors="replace")
    chosen = visibility if visibility in {"PRIVATE", "COMPANY"} else "PRIVATE"
    async with app.state.pool.acquire() as conn:
        document_id = security.new_id()
        await conn.execute(
            """
            INSERT INTO documents (
                id, company_id, owner_id, title, section, visibility, filename, relative_path,
                extracted_text, file_data, sync_status, created_at
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,'lokalno',$11)
            """,
            document_id,
            person["companyId"],
            person["userId"],
            title.strip() or filename.rsplit(".", 1)[0],
            section.strip() or "Opšte",
            chosen,
            filename,
            document_id,
            extracted,
            data,
            security.now(),
        )
    return {"id": document_id, "sync": "lokalno"}


def pdf_text(data: bytes) -> str:
    from io import BytesIO

    from pypdf import PdfReader

    reader = PdfReader(BytesIO(data))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


@app.delete("/v1/documents/{document_id}")
async def delete_document(document_id: str, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT owner_id, visibility FROM documents WHERE company_id = $1 AND id = $2 AND (visibility = 'COMPANY' OR owner_id = $3)",
            person["companyId"],
            document_id,
            person["userId"],
        )
        if not row:
            fail(404, "Nije pronađeno.")
        if row["owner_id"] != person["userId"] and not (person["isAdmin"] and row["visibility"] == "COMPANY"):
            fail(400, "Samo vlasnik ili administrator može obrisati ovaj dokument.")
        await conn.execute("DELETE FROM documents WHERE company_id = $1 AND id = $2", person["companyId"], document_id)
    return {"ok": True}


@app.get("/v1/board")
async def board(person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        agents = await conn.fetch(
            """
            SELECT a.id, a.name, a.accent, a.persona
            FROM agents a
            WHERE a.company_id = $1 AND (a.visibility = 'COMPANY' OR a.owner_id = $2)
            ORDER BY a.name
            """,
            person["companyId"],
            person["userId"],
        )
        tasks = await conn.fetch(
            "SELECT * FROM tasks WHERE company_id = $1 ORDER BY created_at",
            person["companyId"],
        )
    task_rows = [task_json(row) for row in tasks]
    lanes = []
    for agent in agents:
        mine = [task for task in task_rows if task["agentId"] == agent["id"]]
        state = "idle"
        if any(task["status"] == "WAITING" for task in mine):
            state = "waiting"
        elif any(task["status"] == "IN_PROGRESS" for task in mine):
            state = "working"
        lanes.append({"agentId": agent["id"], "name": agent["name"], "accent": agent["accent"], "state": state, "tasks": mine})
    return {"lanes": lanes, "tasks": task_rows}


def task_json(row) -> dict:
    return {
        "id": row["id"],
        "agentId": row["agent_id"],
        "title": row["title"],
        "detail": row["detail"],
        "status": row["status"],
        "dependsOnId": row["depends_on_id"],
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
    }


@app.post("/v1/tasks")
async def create_task(body: TaskBody, person: dict = Depends(viewer)):
    title = body.title.strip()
    if not title:
        fail(400, "Unesite naslov zadatka.")
    async with app.state.pool.acquire() as conn:
        await visible_agent(conn, person, body.agentId)
        task_id = security.new_id()
        stamp = security.now()
        await conn.execute(
            """
            INSERT INTO tasks (id, company_id, agent_id, title, detail, status, depends_on_id, created_at, updated_at)
            VALUES ($1,$2,$3,$4,$5,'TODO',$6,$7,$7)
            """,
            task_id,
            person["companyId"],
            body.agentId,
            title,
            body.detail.strip(),
            body.dependsOnId,
            stamp,
        )
    return {"id": task_id}


@app.post("/v1/tasks/{task_id}/cycle")
async def cycle_task(task_id: str, person: dict = Depends(viewer)):
    order = ["TODO", "IN_PROGRESS", "WAITING", "DONE"]
    async with app.state.pool.acquire() as conn:
        row = await conn.fetchrow("SELECT status FROM tasks WHERE company_id = $1 AND id = $2", person["companyId"], task_id)
        if not row:
            fail(404, "Nije pronađeno.")
        nxt = order[(order.index(row["status"]) + 1) % len(order)] if row["status"] in order else "TODO"
        await conn.execute(
            "UPDATE tasks SET status = $1, updated_at = $2 WHERE company_id = $3 AND id = $4",
            nxt,
            security.now(),
            person["companyId"],
            task_id,
        )
    return {"status": nxt}


@app.put("/v1/tasks/{task_id}/dependency")
async def set_dependency(task_id: str, body: DependencyBody, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        await conn.execute(
            "UPDATE tasks SET depends_on_id = $1, updated_at = $2 WHERE company_id = $3 AND id = $4",
            body.dependsOnId,
            security.now(),
            person["companyId"],
            task_id,
        )
    return {"ok": True}


@app.delete("/v1/tasks/{task_id}")
async def delete_task(task_id: str, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        await conn.execute("UPDATE tasks SET depends_on_id = NULL WHERE company_id = $1 AND depends_on_id = $2", person["companyId"], task_id)
        result = await conn.execute("DELETE FROM tasks WHERE company_id = $1 AND id = $2", person["companyId"], task_id)
    if result.endswith("0"):
        fail(404, "Nije pronađeno.")
    return {"ok": True}


@app.get("/v1/costs")
async def costs(range: str = "month", person: dict = Depends(viewer)):
    admin(person)
    days = {"week": 7, "month": 30}.get(range)
    since = 0 if days is None else security.now() - days * 86400
    async with app.state.pool.acquire() as conn:
        totals = await conn.fetchrow(
            """
            SELECT COALESCE(SUM(cost_ticks), 0) AS ticks,
                   COALESCE(SUM(input_tokens), 0) AS input,
                   COALESCE(SUM(output_tokens), 0) AS output,
                   COALESCE(SUM(cached_tokens), 0) AS cached,
                   COALESCE(SUM(total_tokens), 0) AS total
            FROM usage_records
            WHERE company_id = $1 AND created_at >= $2
            """,
            person["companyId"],
            since,
        )
    return {"range": range, "totals": dict(totals)}


@app.get("/v1/keys")
async def key_status(person: dict = Depends(viewer)):
    admin(person)
    async with app.state.pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT api_key_blob, management_key_blob, collection_id FROM companies WHERE id = $1",
            person["companyId"],
        )
    return {
        "apiConfigured": row["api_key_blob"] is not None,
        "managementConfigured": row["management_key_blob"] is not None,
        "collectionId": row["collection_id"],
    }


@app.put("/v1/keys/api")
async def set_api_key(body: KeyBody, person: dict = Depends(viewer)):
    return await store_key(person, "api_key_blob", body.key)


@app.put("/v1/keys/management")
async def set_management_key(body: KeyBody, person: dict = Depends(viewer)):
    return await store_key(person, "management_key_blob", body.key)


async def store_key(person, column: str, value: str):
    admin(person)
    cleaned = value.strip()
    if len(cleaned) < 8:
        fail(400, "Ključ je prekratak.")
    async with app.state.pool.acquire() as conn:
        key = await security.master_key(conn)
        blob = security.seal(key, cleaned)
        await conn.execute(f"UPDATE companies SET {column} = $1 WHERE id = $2", blob, person["companyId"])
    return {"configured": True}


@app.delete("/v1/keys/api")
async def clear_api_key(person: dict = Depends(viewer)):
    admin(person)
    async with app.state.pool.acquire() as conn:
        await conn.execute("UPDATE companies SET api_key_blob = NULL WHERE id = $1", person["companyId"])
    return {"configured": False}


@app.delete("/v1/keys/management")
async def clear_management_key(person: dict = Depends(viewer)):
    admin(person)
    async with app.state.pool.acquire() as conn:
        await conn.execute("UPDATE companies SET management_key_blob = NULL WHERE id = $1", person["companyId"])
    return {"configured": False}


@app.patch("/v1/company")
async def update_company(body: CompanyBody, person: dict = Depends(viewer)):
    admin(person)
    async with app.state.pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE companies
            SET name = $1, default_system_prompt = $2, theme = COALESCE($3, theme), language = COALESCE($4, language)
            WHERE id = $5
            """,
            body.name.strip() or person["companyName"],
            body.prompt,
            body.theme,
            body.language,
            person["companyId"],
        )
    return {"ok": True}


@app.post("/v1/invitations")
async def create_invitation(body: InviteBody, person: dict = Depends(viewer)):
    admin(person)
    email = security.normalize_email(body.email)
    raw = security.token()
    async with app.state.pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO invitations (id, company_id, email, role, token_hash, expires_at, created_at)
            VALUES ($1, $2, $3, 'ADMIN', $4, $5, $6)
            """,
            security.new_id(),
            person["companyId"],
            email,
            security.sha256_hex(raw),
            security.now() + 14 * 24 * 3600,
            security.now(),
        )
    return {"token": raw, "email": email, "role": "ADMIN"}


@app.post("/v1/register")
async def register(body: RegisterBody):
    if len(body.password) < 8 or not body.name.strip():
        fail(400, "Ime i lozinka od najmanje 8 znakova su obavezni.")
    digest = security.sha256_hex(body.token.strip())
    async with app.state.pool.acquire() as conn:
        invite = await conn.fetchrow(
            "SELECT * FROM invitations WHERE token_hash = $1 AND used_at IS NULL AND expires_at > $2",
            digest,
            security.now(),
        )
        if not invite:
            fail(400, "Pozivnica je istekla ili je već iskorištena.")
        user_id = security.new_id()
        async with conn.transaction():
            await conn.execute(
                """
                INSERT INTO users (id, company_id, name, email, password_hash, role, created_at)
                VALUES ($1, $2, $3, $4, $5, 'ADMIN', $6)
                """,
                user_id,
                invite["company_id"],
                body.name.strip(),
                invite["email"],
                security.hash_password(body.password),
                security.now(),
            )
            await conn.execute("UPDATE invitations SET used_at = $1 WHERE id = $2", security.now(), invite["id"])
        return await open_session(conn, user_id)


@app.post("/v1/employees")
async def create_employee(body: EmployeeBody, person: dict = Depends(viewer)):
    admin(person)
    email = security.normalize_email(body.email)
    if len(body.password) < 8 or not body.name.strip() or "@" not in email:
        fail(400, "Ime, e-pošta i lozinka od 8 znakova su obavezni.")
    async with app.state.pool.acquire() as conn:
        try:
            await conn.execute(
                """
                INSERT INTO users (id, company_id, name, email, password_hash, role, created_at)
                VALUES ($1, $2, $3, $4, $5, 'MEMBER', $6)
                """,
                security.new_id(),
                person["companyId"],
                body.name.strip(),
                email,
                security.hash_password(body.password),
                security.now(),
            )
        except Exception:
            fail(409, "E-pošta je već zauzeta.")
    return {"ok": True, "role": "MEMBER"}


@app.get("/v1/schedules")
async def list_schedules(agentId: str | None = None, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        if agentId:
            rows = await conn.fetch(
                """
                SELECT * FROM agent_schedules
                WHERE company_id = $1 AND owner_id = $2 AND agent_id = $3
                ORDER BY minute_of_day
                """,
                person["companyId"],
                person["userId"],
                agentId,
            )
        else:
            rows = await conn.fetch(
                "SELECT * FROM agent_schedules WHERE company_id = $1 AND owner_id = $2 ORDER BY minute_of_day",
                person["companyId"],
                person["userId"],
            )
    return [schedule_json(row) for row in rows]


def schedule_json(row) -> dict:
    return {
        "id": row["id"],
        "agentId": row["agent_id"],
        "title": row["title"],
        "prompt": row["prompt"],
        "weekdays": row["weekdays"],
        "minuteOfDay": row["minute_of_day"],
        "enabled": bool(row["enabled"]),
        "lastRunAt": row["last_run_at"],
        "lastError": row["last_error"],
    }


@app.post("/v1/schedules")
async def create_schedule(body: ScheduleBody, person: dict = Depends(viewer)):
    prompt = body.prompt.strip()
    if not prompt:
        fail(400, "Unesite poruku za agenta.")
    if body.weekdays <= 0 or body.weekdays > 127 or not 0 <= body.minuteOfDay <= 1439:
        fail(400, "Odaberite barem jedan dan.")
    async with app.state.pool.acquire() as conn:
        await visible_agent(conn, person, body.agentId)
        count = await conn.fetchval(
            "SELECT COUNT(*) FROM agent_schedules WHERE company_id = $1 AND owner_id = $2 AND agent_id = $3",
            person["companyId"],
            person["userId"],
            body.agentId,
        )
        if count >= 8:
            fail(400, "Na jednom agentu može biti najviše osam termina.")
        schedule_id = security.new_id()
        stamp = security.now()
        await conn.execute(
            """
            INSERT INTO agent_schedules (
                id, company_id, owner_id, agent_id, title, prompt, weekdays, minute_of_day,
                enabled, created_at, updated_at
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$10)
            """,
            schedule_id,
            person["companyId"],
            person["userId"],
            body.agentId,
            body.title.strip() or prompt[:80],
            prompt[:2000],
            body.weekdays,
            body.minuteOfDay,
            1 if body.enabled else 0,
            stamp,
        )
    return {"id": schedule_id}


@app.delete("/v1/schedules/{schedule_id}")
async def delete_schedule(schedule_id: str, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        result = await conn.execute(
            "DELETE FROM agent_schedules WHERE company_id = $1 AND owner_id = $2 AND id = $3",
            person["companyId"],
            person["userId"],
            schedule_id,
        )
    if result.endswith("0"):
        fail(404, "Nije pronađeno.")
    return {"ok": True}


@app.get("/v1/directory")
async def directory(person: dict = Depends(viewer)):
    agents = await list_agents(person)
    async with app.state.pool.acquire() as conn:
        company = await conn.fetchrow("SELECT name FROM companies WHERE id = $1", person["companyId"])
    return {"companyName": company["name"], "agents": agents}
