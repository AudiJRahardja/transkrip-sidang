"""SQLite storage for sessions, utterances, speakers and summaries.

Roles live on the speaker, not on each line: when the clerk says "S2 is the prosecutor",
every line of S2 changes at once.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from ..models import SessionInfo, Utterance

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_number TEXT, title TEXT, court TEXT, agenda TEXT,
    started_at TEXT, ended_at TEXT, status TEXT DEFAULT 'live',
    metadata_json TEXT DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS utterances (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    start REAL, "end" REAL, speaker TEXT, text TEXT, raw_text TEXT,
    confidence REAL, edited INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_utt_session ON utterances(session_id, start);
CREATE TABLE IF NOT EXISTS speakers (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    label TEXT NOT NULL, role TEXT, display_name TEXT,
    suggested_role TEXT, confidence REAL,
    PRIMARY KEY (session_id, label)
);
CREATE TABLE IF NOT EXISTS summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    kind TEXT, created_at TEXT, content_json TEXT
);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Repository:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.lock = threading.Lock()

    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self.lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur

    # ------------------------------------------------------------------ sessions
    def create_session(self, info: SessionInfo) -> int:
        cur = self._exec(
            "INSERT INTO sessions (case_number, title, court, agenda, started_at, status, metadata_json) "
            "VALUES (?, ?, ?, ?, ?, 'live', ?)",
            (info.case_number, info.title, info.court, info.agenda, _now(), json.dumps(info.metadata)))
        return cur.lastrowid

    def _session(self, row) -> SessionInfo:
        return SessionInfo(row["case_number"], row["title"], row["court"], row["agenda"], row["id"],
                           row["started_at"], row["ended_at"], row["status"], json.loads(row["metadata_json"]))

    def get_session(self, sid: int) -> SessionInfo | None:
        row = self._exec("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
        return self._session(row) if row else None

    def list_sessions(self) -> list[SessionInfo]:
        return [self._session(r) for r in self._exec("SELECT * FROM sessions ORDER BY id DESC").fetchall()]

    def end_session(self, sid: int) -> None:
        self._exec("UPDATE sessions SET ended_at = ?, status = 'ended' WHERE id = ?", (_now(), sid))

    def delete_session(self, sid: int) -> None:
        self._exec("DELETE FROM sessions WHERE id = ?", (sid,))

    # ------------------------------------------------------------------ utterances
    def add_utterance(self, sid: int, u: Utterance) -> int:
        cur = self._exec(
            'INSERT INTO utterances (session_id, start, "end", speaker, text, raw_text, confidence) '
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sid, u.start, u.end, u.speaker, u.text, u.raw_text, u.confidence))
        if u.speaker:
            self._exec("INSERT OR IGNORE INTO speakers (session_id, label) VALUES (?, ?)", (sid, u.speaker))
        return cur.lastrowid

    def list_utterances(self, sid: int) -> list[Utterance]:
        rows = self._exec(
            'SELECT u.*, COALESCE(s.role, s.suggested_role) AS role_resolved FROM utterances u '
            "LEFT JOIN speakers s ON s.session_id = u.session_id AND s.label = u.speaker "
            "WHERE u.session_id = ? ORDER BY u.start", (sid,)).fetchall()
        return [Utterance(r["start"], r["end"], r["text"], r["raw_text"], r["speaker"], r["role_resolved"],
                          r["confidence"], id=r["id"], edited=bool(r["edited"])) for r in rows]

    def get_utterance(self, uid: int) -> tuple[int, Utterance] | None:
        r = self._exec("SELECT * FROM utterances WHERE id = ?", (uid,)).fetchone()
        if not r:
            return None
        return r["session_id"], Utterance(r["start"], r["end"], r["text"], r["raw_text"], r["speaker"],
                                          confidence=r["confidence"], id=r["id"], edited=bool(r["edited"]))

    def update_utterance(self, uid: int, text: str | None = None, speaker: str | None = None) -> None:
        if text is not None:
            self._exec("UPDATE utterances SET text = ?, edited = 1 WHERE id = ?", (text, uid))
        if speaker is not None:
            self._exec("UPDATE utterances SET speaker = ?, edited = 1 WHERE id = ?", (speaker, uid))
            found = self.get_utterance(uid)
            if found:
                self._exec("INSERT OR IGNORE INTO speakers (session_id, label) VALUES (?, ?)", (found[0], speaker))

    # ------------------------------------------------------------------ speakers
    def upsert_speaker(self, sid: int, label: str, **fields) -> None:
        allowed = {"role", "display_name", "suggested_role", "confidence"}
        fields = {k: v for k, v in fields.items() if k in allowed}
        self._exec("INSERT OR IGNORE INTO speakers (session_id, label) VALUES (?, ?)", (sid, label))
        if fields:
            sets = ", ".join(f"{k} = ?" for k in fields)
            self._exec(f"UPDATE speakers SET {sets} WHERE session_id = ? AND label = ?",
                       (*fields.values(), sid, label))

    def list_speakers(self, sid: int) -> list[dict]:
        rows = self._exec("SELECT * FROM speakers WHERE session_id = ? ORDER BY CAST(SUBSTR(label, 2) AS INTEGER)",
                          (sid,)).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ summaries
    def save_summary(self, sid: int, kind: str, content: dict) -> int:
        cur = self._exec("INSERT INTO summaries (session_id, kind, created_at, content_json) VALUES (?, ?, ?, ?)",
                         (sid, kind, _now(), json.dumps(content, ensure_ascii=False)))
        return cur.lastrowid

    def latest_summary(self, sid: int) -> dict | None:
        r = self._exec("SELECT * FROM summaries WHERE session_id = ? ORDER BY id DESC LIMIT 1", (sid,)).fetchone()
        return {"id": r["id"], "kind": r["kind"], "created_at": r["created_at"],
                "content": json.loads(r["content_json"])} if r else None
