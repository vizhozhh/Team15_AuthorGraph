"""Local chat sessions for the GraphRAG page: several named conversations, saved on disk.

UI-independent so it can be tested without Streamlit. One JSON file holds every session;
writes are atomic, a corrupted file is moved aside instead of crashing the app, and a turn
whose result cannot be serialised stays in memory but is not written to disk.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

MAX_SESSIONS = 50
MAX_TURNS = 100
TITLE_LENGTH = 48


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_title(question: str) -> str:
    text = " ".join(str(question).split())
    return text if len(text) <= TITLE_LENGTH else text[: TITLE_LENGTH - 1].rstrip() + "…"


def _serialisable(value) -> bool:
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
        return True
    except (TypeError, ValueError):
        return False


class ChatSessionStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._sessions: dict[str, dict] = {}
        self._load()

    # ---- persistence -------------------------------------------------
    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            sessions = data["sessions"]
            if not isinstance(sessions, dict):
                raise ValueError("sessions must be an object")
            clean = {}
            for sid, item in sessions.items():
                turns = [t for t in item.get("turns", [])
                         if isinstance(t, dict) and "question" in t and isinstance(t.get("result"), dict)]
                clean[str(sid)] = {"id": str(sid), "title": str(item.get("title") or "Phiên chưa đặt tên"),
                                   "created": item.get("created", _now()), "updated": item.get("updated", _now()),
                                   "turns": turns}
            self._sessions = clean
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            backup = self.path.with_suffix(f".corrupt-{datetime.now().strftime('%Y%m%d%H%M%S')}.json")
            try:
                os.replace(self.path, backup)
            except OSError:
                pass
            self._sessions = {}

    def _save(self) -> None:
        payload = {"version": 1, "sessions": {
            sid: {**s, "turns": [t for t in s["turns"] if _serialisable(t)]} for sid, s in self._sessions.items()}}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    # ---- queries -----------------------------------------------------
    def list(self) -> list[dict]:
        with self._lock:
            return sorted(self._sessions.values(), key=lambda s: s["updated"], reverse=True)

    def get(self, sid: str | None) -> dict | None:
        with self._lock:
            return self._sessions.get(sid) if sid else None

    # ---- mutations ---------------------------------------------------
    def create(self, title: str = "Phiên mới") -> dict:
        with self._lock:
            session = {"id": uuid.uuid4().hex[:12], "title": title, "created": _now(), "updated": _now(), "turns": []}
            self._sessions[session["id"]] = session
            # Drop the least recently used sessions beyond the cap, never the one just created.
            for old in [s["id"] for s in self.list() if s["id"] != session["id"]][MAX_SESSIONS - 1:]:
                del self._sessions[old]
            self._save()
            return session

    def append_turn(self, sid: str, turn: dict) -> dict:
        with self._lock:
            session = self._sessions[sid]
            if not session["turns"] and session["title"] in ("Phiên mới", ""):
                session["title"] = make_title(turn["question"])
            session["turns"].append(turn)
            del session["turns"][:-MAX_TURNS]
            session["updated"] = _now()
            self._save()
            return session

    def rename(self, sid: str, title: str) -> None:
        title = " ".join(str(title).split())[:80]
        if not title:
            raise ValueError("Tên phiên không được để trống.")
        with self._lock:
            self._sessions[sid]["title"] = title
            self._save()

    def delete(self, sid: str) -> None:
        with self._lock:
            self._sessions.pop(sid, None)
            self._save()

    def clear_turns(self, sid: str) -> None:
        with self._lock:
            self._sessions[sid]["turns"] = []
            self._save()
