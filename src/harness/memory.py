"""Async SQLite persistence for sessions, messages, and task checkpoints."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class MemoryStore:
    """Async SQLite store managing session histories, token usage, and checkpoints."""

    def __init__(self, db_path: str | Path = ".harness_state.db") -> None:
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def __aenter__(self) -> MemoryStore:
        await self.initialize()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def initialize(self) -> None:
        """Open the SQLite connection and ensure schema tables exist."""
        if self._conn is not None:
            return
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA foreign_keys = ON;")
        await self._conn.execute("PRAGMA journal_mode = WAL;")
        await self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT,
                tool_calls_json TEXT,
                tool_call_id TEXT,
                name TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session_seq
                ON messages(session_id, seq);

            CREATE TABLE IF NOT EXISTS checkpoints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                step INTEGER NOT NULL,
                summary TEXT NOT NULL,
                state_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_checkpoints_session_step
                ON checkpoints(session_id, step);
            """
        )
        await self._conn.commit()

    async def close(self) -> None:
        """Close the underlying SQLite connection."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("MemoryStore is not initialized. Call initialize() first.")
        return self._conn

    async def create_session(
        self,
        title: str = "New Session",
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Create a new session record or return the existing one if ID matches."""
        conn = self._require_conn()
        sid = session_id or uuid.uuid4().hex[:12]
        existing = await self.get_session(sid)
        if existing is not None:
            return sid

        now = _utc_now_iso()
        await conn.execute(
            """
            INSERT INTO sessions (id, title, created_at, updated_at, metadata_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (sid, title[:200], now, now, json.dumps(metadata or {})),
        )
        await conn.commit()
        return sid

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Fetch session metadata and token counters by ID."""
        conn = self._require_conn()
        async with conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "metadata": json.loads(row["metadata_json"]),
            "prompt_tokens": row["prompt_tokens"],
            "completion_tokens": row["completion_tokens"],
        }

    async def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent sessions ordered by last update descending."""
        conn = self._require_conn()
        async with conn.execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ) as cur:
            rows = await cur.fetchall()
        return [
            {
                "id": r["id"],
                "title": r["title"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
            }
            for r in rows
        ]

    async def append_message(self, session_id: str, message: dict[str, Any]) -> None:
        """Append a single OpenAI-compatible message dict to a session."""
        conn = self._require_conn()
        async with conn.execute(
            "SELECT COALESCE(MAX(seq), -1) + 1 AS next_seq FROM messages WHERE session_id = ?",
            (session_id,),
        ) as cur:
            row = await cur.fetchone()
        next_seq = int(row["next_seq"]) if row else 0
        now = _utc_now_iso()

        tool_calls = message.get("tool_calls")
        await conn.execute(
            """
            INSERT INTO messages (
                session_id, seq, role, content, tool_calls_json, tool_call_id, name, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                next_seq,
                message["role"],
                message.get("content"),
                json.dumps(tool_calls) if tool_calls is not None else None,
                message.get("tool_call_id"),
                message.get("name"),
                now,
            ),
        )
        await conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?",
            (now, session_id),
        )
        await conn.commit()

    async def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        """Load ordered message history for a session in OpenAI chat format."""
        conn = self._require_conn()
        async with conn.execute(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY seq ASC",
            (session_id,),
        ) as cur:
            rows = await cur.fetchall()

        messages: list[dict[str, Any]] = []
        for r in rows:
            msg: dict[str, Any] = {"role": r["role"]}
            if r["content"] is not None:
                msg["content"] = r["content"]
            if r["tool_calls_json"] is not None:
                msg["tool_calls"] = json.loads(r["tool_calls_json"])
            if r["tool_call_id"] is not None:
                msg["tool_call_id"] = r["tool_call_id"]
            if r["name"] is not None:
                msg["name"] = r["name"]
            messages.append(msg)
        return messages

    async def replace_messages(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        """Atomically replace a session's stored messages (used after context compaction)."""
        conn = self._require_conn()
        now = _utc_now_iso()
        await conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        for seq, message in enumerate(messages):
            tool_calls = message.get("tool_calls")
            await conn.execute(
                """
                INSERT INTO messages (
                    session_id, seq, role, content, tool_calls_json, tool_call_id, name, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    seq,
                    message["role"],
                    message.get("content"),
                    json.dumps(tool_calls) if tool_calls is not None else None,
                    message.get("tool_call_id"),
                    message.get("name"),
                    now,
                ),
            )
        await conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        await conn.commit()

    async def save_checkpoint(
        self,
        session_id: str,
        step: int,
        state: dict[str, Any],
        summary: str = "",
    ) -> int:
        """Persist a task checkpoint snapshot and return its row ID."""
        conn = self._require_conn()
        now = _utc_now_iso()
        cur = await conn.execute(
            """
            INSERT INTO checkpoints (session_id, step, summary, state_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, step, summary, json.dumps(state), now),
        )
        await conn.commit()
        return int(cur.lastrowid or 0)

    async def get_latest_checkpoint(self, session_id: str) -> dict[str, Any] | None:
        """Return the most recent checkpoint for a session, if any."""
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT * FROM checkpoints
            WHERE session_id = ?
            ORDER BY step DESC, id DESC
            LIMIT 1
            """,
            (session_id,),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "step": row["step"],
            "summary": row["summary"],
            "state": json.loads(row["state_json"]),
            "created_at": row["created_at"],
        }

    async def list_checkpoints(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """List recent checkpoints for a session."""
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT id, session_id, step, summary, created_at
            FROM checkpoints
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ) as cur:
            rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def record_usage(
        self,
        session_id: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        """Accumulate prompt and completion token counts for a session."""
        conn = self._require_conn()
        await conn.execute(
            """
            UPDATE sessions
            SET prompt_tokens = prompt_tokens + ?,
                completion_tokens = completion_tokens + ?,
                updated_at = ?
            WHERE id = ?
            """,
            (prompt_tokens, completion_tokens, _utc_now_iso(), session_id),
        )
        await conn.commit()
