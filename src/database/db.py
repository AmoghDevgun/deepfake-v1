"""SQLite storage for celebrity embeddings and camera PRNU fingerprints."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np


class Database:
    """Lightweight SQLite wrapper for the deepfake detector."""

    def __init__(self, db_path: str | Path = "deepfake_detector.db") -> None:
        self._path = str(db_path)
        self._conn = sqlite3.connect(self._path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    # ── schema ───────────────────────────────────────────────────
    def _create_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS celebrities (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                name        TEXT    NOT NULL,
                embedding   BLOB    NOT NULL,
                enrolled_at TEXT    DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS camera_fingerprints (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_name TEXT    NOT NULL,
                fingerprint BLOB    NOT NULL,
                width       INTEGER NOT NULL,
                height      INTEGER NOT NULL,
                created_at  TEXT    DEFAULT (datetime('now'))
            );
            """
        )
        self._conn.commit()

    # ── celebrity helpers ────────────────────────────────────────
    def add_celebrity(self, name: str, embedding: np.ndarray) -> int:
        """Store a celebrity embedding. Returns the row id."""
        cur = self._conn.execute(
            "INSERT INTO celebrities (name, embedding) VALUES (?, ?)",
            (name, embedding.astype(np.float32).tobytes()),
        )
        self._conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def get_all_celebrities(self) -> list[dict]:
        """Return all enrolled celebrities as {id, name, embedding}."""
        rows = self._conn.execute(
            "SELECT id, name, embedding FROM celebrities"
        ).fetchall()
        results = []
        for row_id, name, blob in rows:
            emb = np.frombuffer(blob, dtype=np.float32).copy()
            results.append({"id": row_id, "name": name, "embedding": emb})
        return results

    def delete_celebrity(self, name: str) -> int:
        """Delete all entries for a celebrity by name. Returns rows deleted."""
        cur = self._conn.execute(
            "DELETE FROM celebrities WHERE name = ?", (name,)
        )
        self._conn.commit()
        return cur.rowcount

    # ── camera fingerprint helpers ───────────────────────────────
    def add_camera(
        self, camera_name: str, fingerprint: np.ndarray
    ) -> int:
        h, w = fingerprint.shape[:2]
        cur = self._conn.execute(
            "INSERT INTO camera_fingerprints (camera_name, fingerprint, width, height) "
            "VALUES (?, ?, ?, ?)",
            (camera_name, fingerprint.astype(np.float32).tobytes(), w, h),
        )
        self._conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def get_all_cameras(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT id, camera_name, fingerprint, width, height FROM camera_fingerprints"
        ).fetchall()
        results = []
        for row_id, name, blob, w, h in rows:
            fp = np.frombuffer(blob, dtype=np.float32).copy().reshape(h, w)
            results.append({"id": row_id, "camera_name": name, "fingerprint": fp})
        return results

    # ── lifecycle ────────────────────────────────────────────────
    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
