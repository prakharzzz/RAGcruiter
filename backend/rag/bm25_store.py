"""Persistent SQLite FTS5 BM25 store with safe technical-token normalization.

Tokenizer limitations:
- SQLite FTS5's ``unicode61`` tokenizer treats punctuation (``+``, ``#``, ``.``, ``/``, ``-``)
  as separators. Known technical symbols (``C++``, ``C#``, ``Node.js``, ``CI/CD``,
  ``ISO-27001``, ``.NET``) are pre-normalized to canonical alphanumeric tokens so they
  do not collide, while unmapped punctuation-separated tokens split on separators.
- FTS5 performs lexical matching without synonym expansion (e.g., ``k8s`` vs
  ``kubernetes``); semantic retrieval complements these lexical gaps.
"""

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3

from fastapi import status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.core.logging import get_logger
from backend.models.rag import BM25SearchResult, DocumentType, TextChunk

logger = get_logger(__name__)

_TECH_TOKEN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![a-z0-9])c\+\+(?![a-z0-9])"), " cpp "),
    (re.compile(r"(?<![a-z0-9])c#(?![a-z0-9])"), " csharp "),
    (re.compile(r"(?<![a-z0-9])f#(?![a-z0-9])"), " fsharp "),
    (re.compile(r"(?<![a-z0-9])asp\.net(?![a-z0-9])"), " aspnet "),
    (re.compile(r"(?<![a-z0-9])\.net(?![a-z0-9])"), " dotnet "),
    (re.compile(r"(?<![a-z0-9])node\.js(?![a-z0-9])"), " nodejs "),
    (re.compile(r"(?<![a-z0-9])next\.js(?![a-z0-9])"), " nextjs "),
    (re.compile(r"(?<![a-z0-9])vue\.js(?![a-z0-9])"), " vuejs "),
    (re.compile(r"(?<![a-z0-9])ci/cd(?![a-z0-9])"), " cicd "),
)
_HYPHEN_CODE_RE = re.compile(r"\b([a-z]+)-(\d+)\b")
_SAFE_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_text_for_bm25(text: str) -> str:
    """Normalize technical symbols into FTS5-safe alphanumeric tokens."""
    lowered = text.lower()
    for pattern, replacement in _TECH_TOKEN_PATTERNS:
        lowered = pattern.sub(replacement, lowered)
    lowered = _HYPHEN_CODE_RE.sub(r"\1\2", lowered)
    tokens = _SAFE_TOKEN_RE.findall(lowered)
    return " ".join(tokens)


def build_fts5_query(query_text: str) -> str:
    """Convert raw query text into a safe, quoted FTS5 MATCH expression."""
    normalized = normalize_text_for_bm25(query_text)
    if not normalized:
        return ""
    unique_tokens = list(dict.fromkeys(normalized.split()))
    return " OR ".join(f'"{token}"' for token in unique_tokens)


class BM25Store:
    """Persistent SQLite FTS5 lexical index and operation journal."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        persist_dir = Path(self._settings.bm25_persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = persist_dir / self._settings.bm25_db_filename
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection."""
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Create metadata, FTS5 virtual table, and cross-store operation journal."""
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chunks_meta (
                        chunk_id TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL,
                        document_type TEXT NOT NULL,
                        section TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        raw_text TEXT NOT NULL,
                        normalized_text TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunks_meta_doc
                    ON chunks_meta (document_id, document_type)
                    """
                )
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                    USING fts5(chunk_id UNINDEXED, normalized_text, tokenize='unicode61')
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS index_journal (
                        seq INTEGER PRIMARY KEY AUTOINCREMENT,
                        op_id TEXT NOT NULL UNIQUE,
                        document_id TEXT NOT NULL,
                        document_type TEXT NOT NULL,
                        state TEXT NOT NULL,
                        target_chunk_ids_json TEXT NOT NULL,
                        obsolete_chunk_ids_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                cols = {
                    str(row["name"])
                    for row in conn.execute("PRAGMA table_info(index_journal)").fetchall()
                }
                if "seq" not in cols:
                    conn.execute(
                        "ALTER TABLE index_journal RENAME TO index_journal_legacy"
                    )
                    conn.execute(
                        """
                        CREATE TABLE index_journal (
                            seq INTEGER PRIMARY KEY AUTOINCREMENT,
                            op_id TEXT NOT NULL UNIQUE,
                            document_id TEXT NOT NULL,
                            document_type TEXT NOT NULL,
                            state TEXT NOT NULL,
                            target_chunk_ids_json TEXT NOT NULL,
                            obsolete_chunk_ids_json TEXT NOT NULL,
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        INSERT INTO index_journal (
                            op_id, document_id, document_type, state,
                            target_chunk_ids_json, obsolete_chunk_ids_json,
                            created_at, updated_at
                        )
                        SELECT op_id, document_id, document_type, state,
                               target_chunk_ids_json, obsolete_chunk_ids_json,
                               updated_at, updated_at
                        FROM index_journal_legacy
                        ORDER BY updated_at ASC, rowid ASC
                        """
                    )
                    conn.execute("DROP TABLE index_journal_legacy")

    def upsert_chunks(self, chunks: list[TextChunk]) -> None:
        """Idempotently insert or update chunks in SQLite metadata and FTS5."""
        if not chunks:
            return

        with closing(self._connect()) as conn:
            with conn:
                for chunk in chunks:
                    normalized = normalize_text_for_bm25(chunk.text)
                    conn.execute(
                        "DELETE FROM chunks_fts WHERE chunk_id = ?",
                        (chunk.chunk_id,),
                    )
                    conn.execute(
                        """
                        INSERT INTO chunks_meta (
                            chunk_id, document_id, document_type, section,
                            chunk_index, raw_text, normalized_text
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(chunk_id) DO UPDATE SET
                            document_id = excluded.document_id,
                            document_type = excluded.document_type,
                            section = excluded.section,
                            chunk_index = excluded.chunk_index,
                            raw_text = excluded.raw_text,
                            normalized_text = excluded.normalized_text
                        """,
                        (
                            chunk.chunk_id,
                            chunk.metadata.document_id,
                            chunk.metadata.document_type,
                            chunk.metadata.section,
                            chunk.metadata.chunk_index,
                            chunk.text,
                            normalized,
                        ),
                    )
                    conn.execute(
                        "INSERT INTO chunks_fts (chunk_id, normalized_text) VALUES (?, ?)",
                        (chunk.chunk_id, normalized),
                    )

    def get_existing_chunk_ids(
        self,
        document_id: str | None = None,
        document_type: DocumentType | None = None,
    ) -> list[str]:
        """Return stored chunk IDs filtered by optional document_id and document_type."""
        clauses: list[str] = []
        params: list[str] = []
        if document_id is not None:
            clauses.append("document_id = ?")
            params.append(document_id)
        if document_type is not None:
            clauses.append("document_type = ?")
            params.append(document_type)

        sql = "SELECT chunk_id FROM chunks_meta"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY chunk_index ASC, chunk_id ASC"

        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [str(row["chunk_id"]) for row in rows]

    def delete_chunk_ids(self, chunk_ids: list[str]) -> int:
        """Delete specific chunk IDs from both metadata and FTS5 tables."""
        if not chunk_ids:
            return 0
        placeholders = ", ".join("?" for _ in chunk_ids)
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    f"DELETE FROM chunks_fts WHERE chunk_id IN ({placeholders})",
                    chunk_ids,
                )
                cursor = conn.execute(
                    f"DELETE FROM chunks_meta WHERE chunk_id IN ({placeholders})",
                    chunk_ids,
                )
                return int(cursor.rowcount)

    def delete_document_chunks(
        self,
        document_id: str,
        document_type: DocumentType | None = None,
    ) -> int:
        """Delete all chunks belonging to a document and return removed count."""
        existing = self.get_existing_chunk_ids(
            document_id=document_id,
            document_type=document_type,
        )
        return self.delete_chunk_ids(existing)

    def count(self) -> int:
        """Return total number of indexed chunks in the BM25 store."""
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM chunks_meta").fetchone()
        return int(row["cnt"]) if row else 0

    def search(
        self,
        query_text: str,
        top_k: int = 20,
        document_type: DocumentType | None = None,
        document_id: str | None = None,
        document_ids: list[str] | None = None,
        section: str | None = None,
    ) -> list[BM25SearchResult]:
        """Run parameterized FTS5 BM25 search with deterministic ordering."""
        if top_k <= 0:
            raise AppException(
                message="top_k must be greater than zero.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="invalid_top_k",
            )
        if document_id is not None and document_ids is not None:
            raise AppException(
                message="Specify either document_id or document_ids, not both.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="conflicting_document_filters",
            )
        unique_doc_ids = (
            list(dict.fromkeys(document_ids)) if document_ids is not None else None
        )
        if unique_doc_ids is not None and not unique_doc_ids:
            return []
        if not query_text or not query_text.strip():
            return []

        fts_query = build_fts5_query(query_text)
        if not fts_query:
            return []

        clauses = ["chunks_fts MATCH ?"]
        params: list[object] = [fts_query]
        if document_type is not None:
            clauses.append("m.document_type = ?")
            params.append(document_type)
        if document_id is not None:
            clauses.append("m.document_id = ?")
            params.append(document_id)
        elif unique_doc_ids is not None:
            if len(unique_doc_ids) == 1:
                clauses.append("m.document_id = ?")
                params.append(unique_doc_ids[0])
            else:
                placeholders = ", ".join("?" for _ in unique_doc_ids)
                clauses.append(f"m.document_id IN ({placeholders})")
                params.extend(unique_doc_ids)
        if section is not None:
            clauses.append("m.section = ?")
            params.append(section)

        params.append(top_k)
        sql = f"""
            SELECT
                m.chunk_id,
                m.document_id,
                m.document_type,
                m.section,
                m.chunk_index,
                m.raw_text,
                bm25(chunks_fts) AS raw_bm25
            FROM chunks_fts
            JOIN chunks_meta AS m ON m.chunk_id = chunks_fts.chunk_id
            WHERE {" AND ".join(clauses)}
            ORDER BY raw_bm25 ASC, m.chunk_index ASC, m.chunk_id ASC
            LIMIT ?
        """

        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()

        return [
            BM25SearchResult(
                chunk_id=str(row["chunk_id"]),
                document_id=str(row["document_id"]),
                document_type=row["document_type"],
                section=str(row["section"]),
                chunk_index=int(row["chunk_index"]),
                text=str(row["raw_text"]),
                bm25_score=round(max(0.0, -float(row["raw_bm25"])), 6),
            )
            for row in rows
        ]

    # --- Operation Journal helpers for cross-store synchronization ---

    def record_journal_op(
        self,
        op_id: str,
        document_id: str,
        document_type: DocumentType,
        state: str,
        target_chunk_ids: list[str],
        obsolete_chunk_ids: list[str],
    ) -> None:
        """Persist or update a cross-store indexing operation journal entry."""
        now_iso = datetime.now(timezone.utc).isoformat()
        target_json = json.dumps(sorted(set(target_chunk_ids)))
        obsolete_json = json.dumps(sorted(set(obsolete_chunk_ids)))
        with closing(self._connect()) as conn:
            with conn:
                existing = conn.execute(
                    """
                    SELECT document_id, document_type,
                           target_chunk_ids_json, obsolete_chunk_ids_json
                    FROM index_journal
                    WHERE op_id = ?
                    """,
                    (op_id,),
                ).fetchone()

                if existing is not None:
                    if (
                        str(existing["document_id"]) != document_id
                        or str(existing["document_type"]) != document_type
                        or str(existing["target_chunk_ids_json"]) != target_json
                        or str(existing["obsolete_chunk_ids_json"]) != obsolete_json
                    ):
                        raise AppException(
                            message=(
                                "Cannot reuse journal operation ID with differing "
                                "immutable metadata."
                            ),
                            status_code=status.HTTP_409_CONFLICT,
                            code="journal_op_mismatch",
                        )
                    conn.execute(
                        """
                        UPDATE index_journal
                        SET state = ?, updated_at = ?
                        WHERE op_id = ?
                        """,
                        (state, now_iso, op_id),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO index_journal (
                            op_id, document_id, document_type, state,
                            target_chunk_ids_json, obsolete_chunk_ids_json,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            op_id,
                            document_id,
                            document_type,
                            state,
                            target_json,
                            obsolete_json,
                            now_iso,
                            now_iso,
                        ),
                    )

    def get_journal_ops(
        self,
        document_id: str | None = None,
        document_type: DocumentType | None = None,
    ) -> list[dict[str, object]]:
        """Return all journal operations ordered by immutable creation sequence."""
        clauses: list[str] = []
        params: list[str] = []
        if document_id is not None:
            clauses.append("document_id = ?")
            params.append(document_id)
        if document_type is not None:
            clauses.append("document_type = ?")
            params.append(document_type)

        sql = """
            SELECT seq, op_id, document_id, document_type, state,
                   target_chunk_ids_json, obsolete_chunk_ids_json,
                   created_at, updated_at
            FROM index_journal
        """
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY seq ASC"

        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def get_incomplete_journal_ops(self) -> list[dict[str, object]]:
        """Return journal operations eligible for recovery (excludes 'completed', 'superseded', 'rolled_back')."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT seq, op_id, document_id, document_type, state,
                       target_chunk_ids_json, obsolete_chunk_ids_json,
                       created_at, updated_at
                FROM index_journal
                WHERE state NOT IN ('completed', 'superseded', 'rolled_back')
                ORDER BY seq ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]
