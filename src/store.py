"""SQLite-backed state store replacing fragile `pickle` snapshots.

Stores:
- `metadata`: router config (`tau_assign`, `tau_cluster`, `buffer_promote_n`, `next_topic_id`)
- `topics`: topic id, label, description, doc count, and L2-normalized centroid bytes
- `cluster_docs`: bounded rolling sample of texts per topic
- `outlier_buffer`: pending ungrouped emails waiting for cluster promotion
- `processed_emails`: email_id log for idempotency and auditability
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any, Optional

import numpy as np


def _vec_to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _blob_to_vec(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


class SQLiteStateStore:
    """Atomic, crash-safe persistence for the online topic router."""

    def __init__(self, db_path: str = "router_state.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key   TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS topics (
                    topic_id    INTEGER PRIMARY KEY,
                    label       TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    count       INTEGER NOT NULL,
                    centroid    BLOB NOT NULL,
                    created_at  REAL NOT NULL,
                    updated_at  REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cluster_docs (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic_id   INTEGER NOT NULL,
                    text       TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (topic_id) REFERENCES topics(topic_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_cluster_docs_topic
                    ON cluster_docs(topic_id);

                CREATE TABLE IF NOT EXISTS outlier_buffer (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    email_id   TEXT,
                    text       TEXT NOT NULL,
                    embedding  BLOB NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS processed_emails (
                    email_id    TEXT PRIMARY KEY,
                    action      TEXT NOT NULL,
                    topic_id    INTEGER,
                    similarity  REAL,
                    created_at  REAL NOT NULL
                );
                """
            )

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------ #
    # Metadata
    # ------------------------------------------------------------------ #
    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self.conn.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: Any) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO metadata(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )

    def get_next_topic_id(self) -> int:
        raw = self.get_meta("next_topic_id")
        if raw is not None:
            return int(raw)
        row = self.conn.execute("SELECT MAX(topic_id) AS max_id FROM topics").fetchone()
        return (row["max_id"] + 1) if row and row["max_id"] is not None else 0

    def allocate_topic_id(self) -> int:
        tid = self.get_next_topic_id()
        self.set_meta("next_topic_id", tid + 1)
        return tid

    # ------------------------------------------------------------------ #
    # Topics
    # ------------------------------------------------------------------ #
    def upsert_topic(
        self,
        topic_id: int,
        label: str,
        count: int,
        centroid: np.ndarray,
        description: str = "",
    ) -> None:
        now = time.time()
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO topics(topic_id, label, description, count, centroid, created_at, updated_at)
                VALUES(?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(topic_id) DO UPDATE SET
                    label = excluded.label,
                    description = excluded.description,
                    count = excluded.count,
                    centroid = excluded.centroid,
                    updated_at = excluded.updated_at
                """,
                (topic_id, label, description, int(count), _vec_to_blob(centroid), now, now),
            )

    def load_topics(self) -> tuple[dict[int, np.ndarray], dict[int, int], dict[int, str], dict[int, str]]:
        centroids: dict[int, np.ndarray] = {}
        counts: dict[int, int] = {}
        labels: dict[int, str] = {}
        descriptions: dict[int, str] = {}
        rows = self.conn.execute(
            "SELECT topic_id, label, description, count, centroid FROM topics ORDER BY topic_id"
        ).fetchall()
        for row in rows:
            tid = int(row["topic_id"])
            centroids[tid] = _blob_to_vec(row["centroid"])
            counts[tid] = int(row["count"])
            labels[tid] = str(row["label"])
            descriptions[tid] = str(row["description"])
        return centroids, counts, labels, descriptions

    def add_cluster_doc(self, topic_id: int, text: str, max_docs_per_cluster: int) -> None:
        now = time.time()
        with self.conn:
            self.conn.execute(
                "INSERT INTO cluster_docs(topic_id, text, created_at) VALUES(?, ?, ?)",
                (topic_id, text, now),
            )
            # Trim oldest rows beyond max_docs_per_cluster
            self.conn.execute(
                """
                DELETE FROM cluster_docs
                WHERE topic_id = ?
                  AND id NOT IN (
                      SELECT id FROM cluster_docs
                      WHERE topic_id = ?
                      ORDER BY id DESC
                      LIMIT ?
                  )
                """,
                (topic_id, topic_id, max_docs_per_cluster),
            )

    def load_cluster_docs(self, topic_id: Optional[int] = None) -> dict[int, list[str]]:
        if topic_id is not None:
            rows = self.conn.execute(
                "SELECT topic_id, text FROM cluster_docs WHERE topic_id = ? ORDER BY id ASC",
                (topic_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT topic_id, text FROM cluster_docs ORDER BY topic_id ASC, id ASC"
            ).fetchall()
        docs: dict[int, list[str]] = {}
        for row in rows:
            docs.setdefault(int(row["topic_id"]), []).append(str(row["text"]))
        return docs

    # ------------------------------------------------------------------ #
    # Outlier buffer
    # ------------------------------------------------------------------ #
    def add_buffered_email(self, text: str, embedding: np.ndarray, email_id: Optional[str] = None) -> int:
        now = time.time()
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO outlier_buffer(email_id, text, embedding, created_at) VALUES(?, ?, ?, ?)",
                (email_id, text, _vec_to_blob(embedding), now),
            )
            return int(cur.lastrowid)

    def load_buffer(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, email_id, text, embedding, created_at FROM outlier_buffer ORDER BY id ASC"
        ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "email_id": row["email_id"],
                "text": str(row["text"]),
                "embedding": _blob_to_vec(row["embedding"]),
                "created_at": float(row["created_at"]),
            }
            for row in rows
        ]

    def delete_buffer_ids(self, ids: list[int]) -> None:
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self.conn:
            self.conn.execute(f"DELETE FROM outlier_buffer WHERE id IN ({placeholders})", ids)

    def clear_buffer(self) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM outlier_buffer")

    # ------------------------------------------------------------------ #
    # Processed email log (idempotency)
    # ------------------------------------------------------------------ #
    def get_processed_email(self, email_id: str) -> Optional[dict[str, Any]]:
        row = self.conn.execute(
            "SELECT email_id, action, topic_id, similarity, created_at "
            "FROM processed_emails WHERE email_id = ?",
            (email_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "email_id": str(row["email_id"]),
            "action": str(row["action"]),
            "topic_id": int(row["topic_id"]) if row["topic_id"] is not None else None,
            "similarity": float(row["similarity"]) if row["similarity"] is not None else None,
            "created_at": float(row["created_at"]),
        }

    def record_processed_email(
        self,
        email_id: str,
        action: str,
        topic_id: Optional[int] = None,
        similarity: Optional[float] = None,
    ) -> None:
        now = time.time()
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO processed_emails(email_id, action, topic_id, similarity, created_at)
                VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(email_id) DO UPDATE SET
                    action = excluded.action,
                    topic_id = excluded.topic_id,
                    similarity = excluded.similarity,
                    created_at = excluded.created_at
                """,
                (email_id, action, topic_id, similarity, now),
            )
