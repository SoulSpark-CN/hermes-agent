#!/usr/bin/env python3
"""
LanceDB Vector Store Tool — Embedded semantic search for Hermes.

Design philosophy: SQLite-level simplicity.  LanceDB sits on disk as a
single directory (~/.hermes/lancedb/).  No server, no Docker, no config.
The agent calls it when it needs semantic search — not auto-injected.

Architecture:
  sqlite state.db: structured truth (sessions, messages, reviews)
  lancedb/       : semantic retrieval (memories, skills, sessions, knowledge)

Embeddings: sentence-transformers (local, zero API cost, offline-capable).
Model: paraphrase-multilingual-MiniLM-L12-v2 (384d, 120MB, supports zh+en).

Tables:
  memories   — MEMORY.md entries, vectorized at write time
  skills     — SKILL.md full text, vectorized at create/update time
  sessions   — session summaries, vectorized at session end
  knowledge  — legal KB files, vectorized at build time
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Global singletons (lazy-init, thread-safe) ────────────────────────

_db: Any = None
_model: Any = None
_init_lock = threading.Lock()
_initialized = False
_DB_PATH: Optional[Path] = None
_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
_VECTOR_DIM = 384


def _get_db_path() -> Path:
    global _DB_PATH
    if _DB_PATH is None:
        from hermes_constants import get_hermes_home
        _DB_PATH = get_hermes_home() / "lancedb"
    return _DB_PATH


def _ensure_init():
    """Lazy-init LanceDB connection and embedding model (thread-safe)."""
    global _db, _model, _initialized
    if _initialized:
        return
    with _init_lock:
        if _initialized:
            return
        import lancedb
        db_path = str(_get_db_path())
        _db = lancedb.connect(db_path)
        logger.info("LanceDB connected: %s", db_path)

        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(_MODEL_NAME)
        logger.info("Embedding model loaded: %s (%dd)", _MODEL_NAME, _VECTOR_DIM)
        _initialized = True


def _encode(texts: List[str]) -> List[List[float]]:
    """Encode texts to vectors using the shared model."""
    _ensure_init()
    result = _model.encode(texts, normalize_embeddings=True)
    return result.tolist()


# ── Table schemas ──────────────────────────────────────────────────────

import pyarrow as pa

VECTOR_TYPE = pa.list_(pa.float32(), _VECTOR_DIM)

SCHEMAS: Dict[str, pa.Schema] = {
    "memories": pa.schema([
        pa.field("text", pa.string()),
        pa.field("source", pa.string()),
        pa.field("created_at", pa.string()),
        pa.field("vector", VECTOR_TYPE),
    ]),
    "skills": pa.schema([
        pa.field("name", pa.string()),
        pa.field("content", pa.string()),
        pa.field("description", pa.string()),
        pa.field("vector", VECTOR_TYPE),
    ]),
    "sessions": pa.schema([
        pa.field("session_id", pa.string()),
        pa.field("title", pa.string()),
        pa.field("summary", pa.string()),
        pa.field("vector", VECTOR_TYPE),
    ]),
    "knowledge": pa.schema([
        pa.field("text", pa.string()),
        pa.field("source", pa.string()),
        pa.field("chapter", pa.string()),
        pa.field("law_id", pa.string()),
        pa.field("vector", VECTOR_TYPE),
    ]),
}


def _get_table(name: str):
    """Open or create a table with the correct schema."""
    _ensure_init()
    try:
        return _db.open_table(name)
    except Exception:
        schema = SCHEMAS.get(name)
        if schema is None:
            raise ValueError(f"Unknown table: {name}. Valid: {list(SCHEMAS.keys())}")
        return _db.create_table(name, schema=schema)


# ── Tool functions ─────────────────────────────────────────────────────

def vector_search(
    table: str,
    query: str,
    limit: int = 5,
) -> str:
    """Search a LanceDB table using semantic vector similarity.

    Parameters:
        table:  Table name. One of: memories, skills, sessions, knowledge.
                - memories: your past notes and conventions (MEMORY.md)
                - skills: skill descriptions and content (SKILL.md files)
                - sessions: conversation summaries from past sessions
                - knowledge: legal knowledge base entries (法条, 司法解释)
        query:  Natural language search query.  Write what you're looking
                for in plain language — the search understands meaning, not
                just keywords.  Chinese and English both supported.
        limit:  Max results to return (default 5, max 20).

    Returns:
        JSON string with search results.  Each result has the table's
        columns plus a _distance score (lower = more similar).

    Examples:
        vector_search(table="memories", query="git push 失败怎么办")
        vector_search(table="skills", query="微信小程序支付")
        vector_search(table="knowledge", query="砍头息怎么算", limit=3)
    """
    if table not in SCHEMAS:
        return json.dumps({
            "error": f"Unknown table '{table}'. Choose: {list(SCHEMAS.keys())}"
        }, ensure_ascii=False)

    if not query or not query.strip():
        return json.dumps({"error": "query is required"}, ensure_ascii=False)

    limit = max(1, min(limit, 20))

    try:
        tbl = _get_table(name=table)
        if tbl is None:
            return json.dumps({"results": [], "count": 0, "table": table}, ensure_ascii=False)

        vec = _encode([query])[0]
        rows = tbl.search(vec).limit(limit).to_list()

        # Format results — remove raw vector, keep everything else
        results = []
        for r in rows:
            clean = {k: v for k, v in r.items() if k != "vector"}
            results.append(clean)

        return json.dumps({
            "table": table,
            "query": query,
            "count": len(results),
            "results": results,
        }, ensure_ascii=False, default=str)
    except Exception as e:
        logger.error("vector_search failed: %s", e)
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def vector_index(
    table: str,
    items: List[Dict[str, Any]],
) -> str:
    """Add items to a LanceDB table for future vector search.

    Parameters:
        table:  Table name. One of: memories, skills, sessions, knowledge.
        items:  List of dicts.  Must include a 'text' field (or 'content'
                for skills table, 'summary' for sessions table) which
                will be vectorized.  Other fields are stored as-is.

    Returns:
        JSON string with count of indexed items.

    Example:
        vector_index(table="memories", items=[
            {"text": "git push 前必须配 proxy", "source": "MEMORY.md",
             "created_at": "2026-07-13"}
        ])
    """
    if table not in SCHEMAS:
        return json.dumps({
            "error": f"Unknown table '{table}'. Choose: {list(SCHEMAS.keys())}"
        }, ensure_ascii=False)

    if not items:
        return json.dumps({"error": "items is required"}, ensure_ascii=False)

    # Map table to its text field
    _text_field = {
        "memories": "text",
        "skills": "content",
        "sessions": "summary",
        "knowledge": "text",
    }
    text_key = _text_field[table]

    try:
        texts = [item.get(text_key, "") for item in items]
        if not any(texts):
            return json.dumps({"error": f"No '{text_key}' field found in items"}, ensure_ascii=False)

        vectors = _encode(texts)
        for i, item in enumerate(items):
            item["vector"] = vectors[i]

        tbl = _get_table(name=table)
        tbl.add(items)

        return json.dumps({
            "table": table,
            "indexed": len(items),
        }, ensure_ascii=False)
    except Exception as e:
        logger.error("vector_index failed: %s", e)
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def vector_tables() -> str:
    """List all vector tables and their row counts.

    Returns:
        JSON with table names and approximate row counts.
    """
    _ensure_init()
    try:
        info = {}
        for name in SCHEMAS:
            try:
                tbl = _db.open_table(name)
                info[name] = tbl.count_rows()
            except Exception:
                info[name] = 0
        return json.dumps({"tables": info}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ── Tool Registration ────────────────────────────────────────────────────
from tools.registry import registry, tool_error

VECTOR_SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "table": {
            "type": "string",
            "description": "Table name: memories, skills, sessions, or knowledge",
            "enum": ["memories", "skills", "sessions", "knowledge"],
        },
        "query": {
            "type": "string",
            "description": "Natural language search query in Chinese or English. Finds semantically similar content, not just keyword matches.",
        },
        "limit": {
            "type": "integer",
            "description": "Max results (default 5, max 20)",
            "default": 5,
        },
    },
    "required": ["table", "query"],
}

registry.register(
    name="vector_search",
    toolset="memory",
    schema=VECTOR_SEARCH_SCHEMA,
    handler=lambda args, **kw: vector_search(
        table=args.get("table", "memories"),
        query=args.get("query", ""),
        limit=args.get("limit", 5),
    ),
)

VECTOR_INDEX_SCHEMA = {
    "type": "object",
    "properties": {
        "table": {
            "type": "string",
            "description": "Table name: memories, skills, sessions, or knowledge",
            "enum": ["memories", "skills", "sessions", "knowledge"],
        },
        "items": {
            "type": "array",
            "description": "List of items to index. Must include a text field (text/content/summary) which will be vectorized.",
            "items": {"type": "object"},
        },
    },
    "required": ["table", "items"],
}

registry.register(
    name="vector_index",
    toolset="memory",
    schema=VECTOR_INDEX_SCHEMA,
    handler=lambda args, **kw: vector_index(
        table=args.get("table", "memories"),
        items=args.get("items", []),
    ),
)

VECTOR_TABLES_SCHEMA = {
    "type": "object",
    "properties": {},
}

registry.register(
    name="vector_tables",
    toolset="memory",
    schema=VECTOR_TABLES_SCHEMA,
    handler=lambda args, **kw: vector_tables(),
)
