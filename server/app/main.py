import json
import logging
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from app import security
from app.db import create_pool

XAI = "https://api.x.ai/v1/responses"
TOOLS = {"file_search", "web_search", "x_search", "code_interpreter"}
ACCENTS = {"teal", "ink", "live", "working", "waiting"}


async def ensure_env_member(pool) -> None:
    email = os.environ.get("YOSH_MEMBER_EMAIL", "").strip().lower()
    name = os.environ.get("YOSH_MEMBER_NAME", "").strip()
    password_hash = os.environ.get("YOSH_MEMBER_HASH", "").strip()
    if not (email and name and password_hash.startswith("$2") and len(password_hash) == 60):
        return
    member_id = os.environ.get("YOSH_MEMBER_ID", "").strip() or security.new_id()
    try:
        created = float(os.environ.get("YOSH_MEMBER_CREATED", "") or 0)
    except ValueError:
        created = 0
    if created <= 0:
        created = security.now()
    try:
        async with pool.acquire() as conn:
            status = await conn.execute(
                """
                INSERT INTO users (id, company_id, name, email, password_hash, role, created_at)
                SELECT $1, id, $2, $3, $4, 'MEMBER', $5
                FROM companies
                WHERE slug = 'yosh'
                ON CONFLICT (email) DO NOTHING
                """,
                member_id,
                name,
                email,
                password_hash,
                created,
            )
        logging.getLogger("uvicorn.error").info("member copy %s %s", email, status)
    except Exception:
        logging.getLogger("uvicorn.error").exception("member copy skipped")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pool = await create_pool()
    await ensure_env_member(app.state.pool)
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


class SchedulePatch(BaseModel):
    enabled: bool | None = None
    markRan: bool = False
    lastError: str | None = None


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
        company = await conn.fetchrow(
            """
            SELECT name, default_system_prompt, theme, language, logo_data IS NOT NULL AS has_logo, api_key_blob
            FROM companies WHERE id = $1
            """,
            person["companyId"],
        )
        key = await security.master_key(conn)
        live = security.open_secret(key, company["api_key_blob"]) is not None
    return {
        **person,
        "companyName": company["name"],
        "mode": "live" if live else "demo",
        "theme": company["theme"],
        "language": company["language"],
        "prompt": company["default_system_prompt"] or "",
        "hasLogo": bool(company["has_logo"]),
    }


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
        "hasAvatar": row["avatar_data"] is not None,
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
    # An agent may rely only on MCP servers, with no built-in tool.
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
        return await decorate_conversations(conn, person, rows)


async def decorate_conversations(conn, person, rows) -> list[dict]:
    agents = {
        row["id"]: row["name"]
        for row in await conn.fetch("SELECT id, name FROM agents WHERE company_id = $1", person["companyId"])
    }
    grouped: dict[str, list[str]] = {}
    participants = await conn.fetch(
        """
        SELECT p.conversation_id, a.name
        FROM conversation_participants p
        JOIN agents a ON a.id = p.agent_id
        WHERE p.company_id = $1
        ORDER BY p.position
        """,
        person["companyId"],
    )
    for row in participants:
        grouped.setdefault(row["conversation_id"], []).append(row["name"])
    items = []
    for row in rows:
        item = conversation_json(row)
        item["agentName"] = agents.get(row["agent_id"])
        item["participantNames"] = grouped.get(row["id"], [])
        items.append(item)
    return items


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
            SELECT m.*, a.name AS speaker_name
            FROM messages m
            LEFT JOIN agents a ON a.id = m.speaker_agent_id
            WHERE m.company_id = $1 AND m.conversation_id = $2
            ORDER BY m.created_at
            """,
            person["companyId"],
            conversation_id,
        )
        citations = await conn.fetch(
            """
            SELECT * FROM citations
            WHERE company_id = $1 AND message_id = ANY($2::text[])
            ORDER BY position
            """,
            person["companyId"],
            [row["id"] for row in rows],
        )
    grouped: dict[str, list[dict]] = {}
    for row in citations:
        grouped.setdefault(row["message_id"], []).append(
            {"id": row["id"], "title": row["title"], "uri": row["uri"], "snippet": row["snippet"]}
        )
    return [
        {
            "id": row["id"],
            "conversationId": row["conversation_id"],
            "role": row["role"],
            "content": row["content"],
            "speakerAgentId": row["speaker_agent_id"],
            "speakerName": row["speaker_name"],
            "createdAt": row["created_at"],
            "citations": grouped.get(row["id"], []),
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
        return (await decorate_conversations(conn, person, [row]))[0]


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
        return (await decorate_conversations(conn, person, [row]))[0]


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
                if api_key:
                    reply, usage = await speak(
                        api_key, agent, company["collection_id"], instructions, payload, conversation_id, person["userId"], conn
                    )
                else:
                    reply, usage = await demo_reply(conn, person, payload[-1]["content"])
                yield event("delta", {"text": reply})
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


async def speak(api_key, agent, collection_id, instructions, payload, conversation_id, user_id, conn):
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
    servers = await conn.fetch(
        """
        SELECT * FROM mcp_servers
        WHERE company_id = $1 AND (agent_id IS NULL OR agent_id = $2)
        ORDER BY CASE WHEN agent_id IS NULL THEN 0 ELSE 1 END, label
        """,
        agent["company_id"],
        agent["id"],
    )
    master = await security.master_key(conn)
    for row in servers:
        item = {"type": "mcp", "server_url": row["url"], "server_label": row["label"]}
        if row["description"]:
            item["server_description"] = row["description"]
        raw_allowed = row["allowed_tools"] or ""
        try:
            allowed = json.loads(raw_allowed)
        except json.JSONDecodeError:
            allowed = [part.strip() for part in raw_allowed.split(",") if part.strip()]
        if isinstance(allowed, list) and allowed:
            item["allowed_tools"] = allowed
        token = security.open_secret(master, row["authorization_blob"])
        if token:
            item["authorization"] = token
        tools.append(item)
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


async def demo_reply(conn, person, question: str):
    words = [word for word in question.lower().split() if len(word) > 3][:8]
    rows = await conn.fetch(
        """
        SELECT title, section, extracted_text
        FROM documents
        WHERE company_id = $1 AND (visibility = 'COMPANY' OR owner_id = $2)
        ORDER BY created_at DESC
        """,
        person["companyId"],
        person["userId"],
    )
    snippets = []
    for row in rows:
        body = row["extracted_text"] or ""
        lowered = body.lower()
        if words and not any(word in lowered for word in words):
            continue
        snippets.append((row["title"], row["section"], " ".join(body.split())[:360]))
        if len(snippets) == 4:
            break
    parts = [
        "Ovo je lokalna simulacija. Mreža nije pozvana jer API ključ nije postavljen.",
        "",
        "Pitanje: " + question.strip(),
    ]
    if not snippets:
        parts += ["", "U dokumentima kompanije nema isječka koji bih mogao citirati."]
    else:
        parts += ["", "Izdvojeni tekst, označen kao lokalni:"]
        for index, (title, section, text) in enumerate(snippets, start=1):
            parts += ["", f"{index}. {title} ({section})", text]
        parts += ["", "Gornji isječci su iz dokumenata ove kompanije, ne iz xAI kolekcije."]
    text = "\n".join(parts)
    return text, {
        "input": len(question),
        "output": len(text),
        "cached": 0,
        "total": len(question) + len(text),
        "ticks": len(text) * 15 * 10_000,
    }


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
            "companyId": person["companyId"],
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
        people = await conn.fetch(
            """
            SELECT r.user_id AS id, COALESCE(u.name, 'Nepoznat korisnik') AS name,
                   COALESCE(SUM(r.cost_ticks), 0) AS ticks, COALESCE(SUM(r.total_tokens), 0) AS tokens
            FROM usage_records r
            LEFT JOIN users u ON u.id = r.user_id
            WHERE r.company_id = $1 AND r.created_at >= $2
            GROUP BY r.user_id, u.name
            ORDER BY ticks DESC
            """,
            person["companyId"],
            since,
        )
        agents = await conn.fetch(
            """
            SELECT COALESCE(r.agent_id, '') AS id,
                   CASE WHEN a.id IS NULL THEN 'Obrisan agent' ELSE a.name END AS name,
                   COALESCE(SUM(r.cost_ticks), 0) AS ticks, COALESCE(SUM(r.total_tokens), 0) AS tokens
            FROM usage_records r
            LEFT JOIN agents a ON a.id = r.agent_id
            WHERE r.company_id = $1 AND r.created_at >= $2
            GROUP BY r.agent_id, a.id, a.name
            ORDER BY ticks DESC
            """,
            person["companyId"],
            since,
        )
        models = await conn.fetch(
            """
            SELECT r.model AS id, r.model AS name,
                   COALESCE(SUM(r.cost_ticks), 0) AS ticks, COALESCE(SUM(r.total_tokens), 0) AS tokens
            FROM usage_records r
            WHERE r.company_id = $1 AND r.created_at >= $2
            GROUP BY r.model
            ORDER BY ticks DESC
            """,
            person["companyId"],
            since,
        )
    def slices(rows):
        return [{"id": row["id"], "name": row["name"], "ticks": row["ticks"], "tokens": row["tokens"]} for row in rows]
    return {
        "range": range,
        "totals": dict(totals),
        "people": slices(people),
        "agents": slices(agents),
        "models": slices(models),
    }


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
        "companyId": row["company_id"],
        "ownerId": row["owner_id"],
        "enabled": bool(row["enabled"]),
        "lastRunAt": row["last_run_at"],
        "lastError": row["last_error"],
        "createdAt": row["created_at"],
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
        row = await conn.fetchrow("SELECT * FROM agent_schedules WHERE id = $1", schedule_id)
    return schedule_json(row)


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
        people = await conn.fetch(
            "SELECT id, name, email, role FROM users WHERE company_id = $1 ORDER BY name",
            person["companyId"],
        )
    return {
        "companyName": company["name"],
        "people": [{"id": row["id"], "name": row["name"], "email": row["email"], "role": row["role"]} for row in people],
        "agents": agents,
    }


@app.get("/v1/invitations")
async def list_invitations(person: dict = Depends(viewer)):
    admin(person)
    async with app.state.pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, email, role, expires_at FROM invitations
            WHERE company_id = $1 AND used_at IS NULL AND expires_at > $2
            ORDER BY created_at DESC
            """,
            person["companyId"],
            security.now(),
        )
    return [
        {"id": row["id"], "email": row["email"], "role": row["role"], "expiresAt": row["expires_at"]}
        for row in rows
    ]


@app.get("/v1/invitations/preview")
async def preview_invitation(token: str):
    async with app.state.pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT i.email, i.role, c.name AS company_name
            FROM invitations i JOIN companies c ON c.id = i.company_id
            WHERE i.token_hash = $1 AND i.used_at IS NULL AND i.expires_at > $2
            """,
            security.sha256_hex(token.strip()),
            security.now(),
        )
    if not row:
        fail(400, "Pozivnica je istekla ili je već iskorištena.")
    return {"companyName": row["company_name"], "email": row["email"], "role": row["role"]}


@app.patch("/v1/schedules/{schedule_id}")
async def patch_schedule(schedule_id: str, body: SchedulePatch, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM agent_schedules WHERE company_id = $1 AND owner_id = $2 AND id = $3",
            person["companyId"],
            person["userId"],
            schedule_id,
        )
        if not row:
            fail(404, "Nije pronađeno.")
        enabled = row["enabled"] if body.enabled is None else (1 if body.enabled else 0)
        last_run = security.now() if body.markRan else row["last_run_at"]
        last_error = body.lastError if body.markRan else row["last_error"]
        await conn.execute(
            """
            UPDATE agent_schedules
            SET enabled = $1, last_run_at = $2, last_error = $3, updated_at = $4
            WHERE id = $5
            """,
            enabled,
            last_run,
            last_error,
            security.now(),
            schedule_id,
        )
        saved = await conn.fetchrow("SELECT * FROM agent_schedules WHERE id = $1", schedule_id)
    return schedule_json(saved)


@app.get("/v1/mcp")
async def list_mcp(agentId: str | None = None, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        if agentId:
            await visible_agent(conn, person, agentId)
            rows = await conn.fetch(
                "SELECT * FROM mcp_servers WHERE company_id = $1 AND agent_id = $2 ORDER BY label",
                person["companyId"],
                agentId,
            )
        else:
            admin(person)
            rows = await conn.fetch(
                "SELECT * FROM mcp_servers WHERE company_id = $1 AND agent_id IS NULL ORDER BY label",
                person["companyId"],
            )
    return [
        {
            "id": row["id"],
            "label": row["label"],
            "url": row["url"],
            "detail": row["description"],
            "allowed": row["allowed_tools"],
            "hasAuthorization": row["authorization_blob"] is not None,
        }
        for row in rows
    ]


@app.put("/v1/mcp")
async def save_mcp(body: MCPBody, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        if body.agentId:
            current = await visible_agent(conn, person, body.agentId)
            if current["owner_id"] != person["userId"] and not (person["isAdmin"] and current["visibility"] == "COMPANY"):
                fail(400, "Samo vlasnik ili administrator može mijenjati MCP ovog agenta.")
        else:
            admin(person)
        key = await security.master_key(conn)
        existing = await conn.fetch(
            "SELECT id, label, authorization_blob FROM mcp_servers WHERE company_id = $1 AND agent_id IS NOT DISTINCT FROM $2",
            person["companyId"],
            body.agentId,
        )
        kept = {row["label"]: row["authorization_blob"] for row in existing}
        kept_by_id = {row["id"]: row["authorization_blob"] for row in existing}
        async with conn.transaction():
            await conn.execute(
                "DELETE FROM mcp_servers WHERE company_id = $1 AND agent_id IS NOT DISTINCT FROM $2",
                person["companyId"],
                body.agentId,
            )
            for item in body.servers:
                label = str(item.get("label", "")).strip()[:40]
                url = str(item.get("url", "")).strip()
                if not label or not url.startswith("https://"):
                    fail(400, "MCP mora imati oznaku i https adresu.")
                secret = str(item.get("authorization") or "").strip()
                if item.get("dropAuthorization"):
                    blob = None
                elif secret:
                    blob = security.seal(key, secret)
                else:
                    blob = kept_by_id.get(str(item.get("id") or "")) or kept.get(label)
                allowed = str(item.get("allowed") or "")[:500]
                await conn.execute(
                    """
                    INSERT INTO mcp_servers (
                        id, company_id, agent_id, label, url, description, allowed_tools, authorization_blob, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
                    """,
                    security.new_id(),
                    person["companyId"],
                    body.agentId,
                    label,
                    url[:300],
                    str(item.get("detail") or "")[:200],
                    allowed,
                    blob,
                    security.now(),
                )
    return await list_mcp(body.agentId, person)


@app.get("/v1/company/logo")
async def company_logo(person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        data = await conn.fetchval("SELECT logo_data FROM companies WHERE id = $1", person["companyId"])
    if not data:
        fail(404, "Nije pronađeno.")
    return Response(content=bytes(data), media_type="application/octet-stream")


@app.put("/v1/company/logo")
async def set_company_logo(request: Request, person: dict = Depends(viewer)):
    admin(person)
    data = await request.body()
    if len(data) > 4 * 1024 * 1024:
        fail(400, "Logo je veći od 4 MB.")
    if not (data.startswith(b"\x89PNG") or data.startswith(b"\xff\xd8\xff")):
        fail(400, "Fajl nije slika.")
    async with app.state.pool.acquire() as conn:
        await conn.execute("UPDATE companies SET logo_data = $1 WHERE id = $2", data, person["companyId"])
    return {"ok": True}


@app.delete("/v1/company/logo")
async def clear_company_logo(person: dict = Depends(viewer)):
    admin(person)
    async with app.state.pool.acquire() as conn:
        await conn.execute("UPDATE companies SET logo_data = NULL WHERE id = $1", person["companyId"])
    return {"ok": True}


@app.get("/v1/agents/{agent_id}/avatar")
async def agent_avatar(agent_id: str, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        await visible_agent(conn, person, agent_id)
        data = await conn.fetchval(
            "SELECT avatar_data FROM agents WHERE company_id = $1 AND id = $2",
            person["companyId"],
            agent_id,
        )
    if not data:
        fail(404, "Nije pronađeno.")
    return Response(content=bytes(data), media_type="application/octet-stream")


@app.put("/v1/agents/{agent_id}/avatar")
async def set_agent_avatar(agent_id: str, request: Request, person: dict = Depends(viewer)):
    data = await request.body()
    if len(data) > 4 * 1024 * 1024:
        fail(400, "Slika je veća od 4 MB.")
    if not (data.startswith(b"\x89PNG") or data.startswith(b"\xff\xd8\xff")):
        fail(400, "Fajl nije slika.")
    async with app.state.pool.acquire() as conn:
        current = await visible_agent(conn, person, agent_id)
        if current["owner_id"] != person["userId"] and not (person["isAdmin"] and current["visibility"] == "COMPANY"):
            fail(400, "Samo vlasnik ili administrator može mijenjati ovog agenta.")
        await conn.execute(
            "UPDATE agents SET avatar_data = $1 WHERE company_id = $2 AND id = $3",
            data,
            person["companyId"],
            agent_id,
        )
    return {"ok": True}


@app.delete("/v1/agents/{agent_id}/avatar")
async def clear_agent_avatar(agent_id: str, person: dict = Depends(viewer)):
    async with app.state.pool.acquire() as conn:
        current = await visible_agent(conn, person, agent_id)
        if current["owner_id"] != person["userId"] and not (person["isAdmin"] and current["visibility"] == "COMPANY"):
            fail(400, "Samo vlasnik ili administrator može mijenjati ovog agenta.")
        await conn.execute(
            "UPDATE agents SET avatar_data = NULL WHERE company_id = $1 AND id = $2",
            person["companyId"],
            agent_id,
        )
    return {"ok": True}


@app.post("/v1/collections")
async def create_collection(person: dict = Depends(viewer)):
    admin(person)
    async with app.state.pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT name, collection_id, management_key_blob FROM companies WHERE id = $1",
            person["companyId"],
        )
        if row["collection_id"]:
            return {"collectionId": row["collection_id"]}
        key = await security.master_key(conn)
        management = security.open_secret(key, row["management_key_blob"])
        if not management:
            fail(400, "Management ključ nije postavljen.")
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                "https://management-api.x.ai/v1/collections",
                headers={"Authorization": f"Bearer {management}"},
                json={"collection_name": row["name"]},
            )
        if response.status_code >= 300:
            fail(400, "Kolekcija nije napravljena.")
        identifier = response.json().get("collection_id")
        if not identifier:
            fail(400, "Kolekcija nije napravljena.")
        await conn.execute(
            "UPDATE companies SET collection_id = $1 WHERE id = $2",
            identifier,
            person["companyId"],
        )
    return {"collectionId": identifier}
