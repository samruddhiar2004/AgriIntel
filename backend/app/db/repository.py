"""Operational database repository (PostgreSQL/SQLAlchemy when available, SQLite fallback)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.security import hash_password


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class OperationalRepository:
    """Manages users, agronomist recommendation reviews, and audit logs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.backend_kind = self._detect_backend()
        self._pg_engine = None
        if self.backend_kind == "postgresql":
            self._init_postgresql()
        else:
            self._init_sqlite()
        self.ensure_seed_users()

    def _detect_backend(self) -> str:
        if not self.settings.database_url.startswith("postgresql"):
            return "sqlite_local"
        try:
            from sqlalchemy import create_engine, text  # type: ignore

            eng = create_engine(self.settings.database_url, pool_pre_ping=True)
            with eng.connect() as conn:
                conn.execute(text("SELECT 1"))
            self._pg_engine = eng
            return "postgresql"
        except Exception:
            return "sqlite_local"

    def _init_postgresql(self) -> None:
        from backend.app.db.models import Base  # type: ignore

        assert self._pg_engine is not None
        Base.metadata.create_all(self._pg_engine)

    def _sqlite_conn(self) -> sqlite3.Connection:
        self.settings.sqlite_fallback_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.settings.sqlite_fallback_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite(self) -> None:
        with self._sqlite_conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agronomist_reviews (
                    farmer_id TEXT PRIMARY KEY,
                    review_status TEXT NOT NULL,
                    agronomist_notes TEXT,
                    modified_action TEXT,
                    reviewed_by TEXT,
                    reviewed_at TEXT,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor_username TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_resource TEXT,
                    details TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    def ensure_seed_users(self) -> None:
        """Seed initial role accounts if users table is empty."""
        defaults = [
            ("admin", "AgriIntel Administrator", "admin", "AgriAdmin#2026"),
            ("agronomist", "Lead Sugarcane Agronomist", "agronomist", "AgriAgro#2026"),
            ("analyst", "Research Data Analyst", "analyst", "AgriAnalyst#2026"),
        ]
        if self.backend_kind == "postgresql":
            from sqlalchemy.orm import Session  # type: ignore
            from backend.app.db.models import UserModel  # type: ignore

            with Session(self._pg_engine) as s:
                if s.query(UserModel).count() == 0:
                    for uname, fname, role, pwd in defaults:
                        s.add(
                            UserModel(
                                username=uname,
                                full_name=fname,
                                role=role,
                                password_hash=hash_password(pwd),
                                is_active=True,
                            )
                        )
                    s.commit()
            return

        with self._sqlite_conn() as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if cnt == 0:
                now = _utc_iso()
                for uname, fname, role, pwd in defaults:
                    conn.execute(
                        "INSERT INTO users (username, full_name, role, password_hash, is_active, created_at) VALUES (?, ?, ?, ?, 1, ?)",
                        (uname, fname, role, hash_password(pwd), now),
                    )
                conn.commit()

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        if self.backend_kind == "postgresql":
            from sqlalchemy.orm import Session  # type: ignore
            from backend.app.db.models import UserModel  # type: ignore

            with Session(self._pg_engine) as s:
                u = s.query(UserModel).filter(UserModel.username == username).first()
                if not u:
                    return None
                return {
                    "id": u.id,
                    "username": u.username,
                    "full_name": u.full_name,
                    "role": u.role,
                    "password_hash": u.password_hash,
                    "is_active": bool(u.is_active),
                    "created_at": u.created_at.isoformat(),
                }

        with self._sqlite_conn() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            if not row:
                return None
            return {
                "id": row["id"],
                "username": row["username"],
                "full_name": row["full_name"],
                "role": row["role"],
                "password_hash": row["password_hash"],
                "is_active": bool(row["is_active"]),
                "created_at": row["created_at"],
            }

    def list_users(self) -> list[dict[str, Any]]:
        if self.backend_kind == "postgresql":
            from sqlalchemy.orm import Session  # type: ignore
            from backend.app.db.models import UserModel  # type: ignore

            with Session(self._pg_engine) as s:
                return [
                    {
                        "id": u.id,
                        "username": u.username,
                        "full_name": u.full_name,
                        "role": u.role,
                        "is_active": bool(u.is_active),
                        "created_at": u.created_at.isoformat(),
                    }
                    for u in s.query(UserModel).order_by(UserModel.id).all()
                ]

        with self._sqlite_conn() as conn:
            rows = conn.execute(
                "SELECT id, username, full_name, role, is_active, created_at FROM users ORDER BY id"
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "username": r["username"],
                    "full_name": r["full_name"],
                    "role": r["role"],
                    "is_active": bool(r["is_active"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def create_user(self, username: str, full_name: str, role: str, password: str) -> dict[str, Any]:
        if role not in ("admin", "agronomist", "analyst"):
            raise ValueError("Invalid role; must be admin, agronomist, or analyst.")
        if self.get_user_by_username(username) is not None:
            raise ValueError(f"User '{username}' already exists.")
        pwd_hash = hash_password(password)
        now = _utc_iso()
        if self.backend_kind == "postgresql":
            from sqlalchemy.orm import Session  # type: ignore
            from backend.app.db.models import UserModel  # type: ignore

            with Session(self._pg_engine) as s:
                u = UserModel(
                    username=username,
                    full_name=full_name,
                    role=role,
                    password_hash=pwd_hash,
                    is_active=True,
                )
                s.add(u)
                s.commit()
                s.refresh(u)
                return {
                    "id": u.id,
                    "username": u.username,
                    "full_name": u.full_name,
                    "role": u.role,
                    "is_active": bool(u.is_active),
                    "created_at": u.created_at.isoformat(),
                }

        with self._sqlite_conn() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, full_name, role, password_hash, is_active, created_at) VALUES (?, ?, ?, ?, 1, ?)",
                (username, full_name, role, pwd_hash, now),
            )
            conn.commit()
            return {
                "id": cur.lastrowid,
                "username": username,
                "full_name": full_name,
                "role": role,
                "is_active": True,
                "created_at": now,
            }

    def get_review(self, farmer_id: str) -> dict[str, Any] | None:
        if self.backend_kind == "postgresql":
            from sqlalchemy.orm import Session  # type: ignore
            from backend.app.db.models import AgronomistReviewModel  # type: ignore

            with Session(self._pg_engine) as s:
                r = s.query(AgronomistReviewModel).filter(AgronomistReviewModel.farmer_id == farmer_id).first()
                if not r:
                    return None
                return {
                    "farmer_id": r.farmer_id,
                    "review_status": r.review_status,
                    "agronomist_notes": r.agronomist_notes,
                    "modified_action": r.modified_action,
                    "reviewed_by": r.reviewed_by,
                    "reviewed_at": r.reviewed_at.isoformat() if r.reviewed_at else None,
                }

        with self._sqlite_conn() as conn:
            row = conn.execute(
                "SELECT * FROM agronomist_reviews WHERE farmer_id = ?", (farmer_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_all_reviews(self) -> dict[str, dict[str, Any]]:
        if self.backend_kind == "postgresql":
            from sqlalchemy.orm import Session  # type: ignore
            from backend.app.db.models import AgronomistReviewModel  # type: ignore

            with Session(self._pg_engine) as s:
                return {
                    r.farmer_id: {
                        "farmer_id": r.farmer_id,
                        "review_status": r.review_status,
                        "agronomist_notes": r.agronomist_notes,
                        "modified_action": r.modified_action,
                        "reviewed_by": r.reviewed_by,
                        "reviewed_at": r.reviewed_at.isoformat() if r.reviewed_at else None,
                    }
                    for r in s.query(AgronomistReviewModel).all()
                }

        with self._sqlite_conn() as conn:
            rows = conn.execute("SELECT * FROM agronomist_reviews").fetchall()
            return {r["farmer_id"]: dict(r) for r in rows}

    def upsert_review(
        self,
        farmer_id: str,
        review_status: str,
        agronomist_notes: str | None,
        modified_action: str | None,
        reviewed_by: str,
    ) -> dict[str, Any]:
        now = _utc_iso()
        if self.backend_kind == "postgresql":
            from sqlalchemy.orm import Session  # type: ignore
            from backend.app.db.models import AgronomistReviewModel  # type: ignore

            now_dt = datetime.now(timezone.utc)
            with Session(self._pg_engine) as s:
                r = s.query(AgronomistReviewModel).filter(AgronomistReviewModel.farmer_id == farmer_id).first()
                if r is None:
                    r = AgronomistReviewModel(
                        farmer_id=farmer_id,
                        review_status=review_status,
                        agronomist_notes=agronomist_notes,
                        modified_action=modified_action,
                        reviewed_by=reviewed_by,
                        reviewed_at=now_dt,
                        updated_at=now_dt,
                    )
                    s.add(r)
                else:
                    r.review_status = review_status
                    r.agronomist_notes = agronomist_notes
                    r.modified_action = modified_action
                    r.reviewed_by = reviewed_by
                    r.reviewed_at = now_dt
                    r.updated_at = now_dt
                s.commit()
            return self.get_review(farmer_id)  # type: ignore

        with self._sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO agronomist_reviews (farmer_id, review_status, agronomist_notes, modified_action, reviewed_by, reviewed_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(farmer_id) DO UPDATE SET
                    review_status=excluded.review_status,
                    agronomist_notes=excluded.agronomist_notes,
                    modified_action=excluded.modified_action,
                    reviewed_by=excluded.reviewed_by,
                    reviewed_at=excluded.reviewed_at,
                    updated_at=excluded.updated_at
                """,
                (farmer_id, review_status, agronomist_notes, modified_action, reviewed_by, now, now),
            )
            conn.commit()
        return self.get_review(farmer_id)  # type: ignore

    def add_audit_log(
        self,
        actor_username: str,
        actor_role: str,
        action: str,
        target_resource: str | None = None,
        details: str | None = None,
    ) -> None:
        now = _utc_iso()
        if self.backend_kind == "postgresql":
            from sqlalchemy.orm import Session  # type: ignore
            from backend.app.db.models import AuditLogModel  # type: ignore

            with Session(self._pg_engine) as s:
                s.add(
                    AuditLogModel(
                        actor_username=actor_username,
                        actor_role=actor_role,
                        action=action,
                        target_resource=target_resource,
                        details=details,
                    )
                )
                s.commit()
            return

        with self._sqlite_conn() as conn:
            conn.execute(
                "INSERT INTO audit_logs (actor_username, actor_role, action, target_resource, details, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (actor_username, actor_role, action, target_resource, details, now),
            )
            conn.commit()

    def list_audit_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        if self.backend_kind == "postgresql":
            from sqlalchemy.orm import Session  # type: ignore
            from backend.app.db.models import AuditLogModel  # type: ignore

            with Session(self._pg_engine) as s:
                rows = s.query(AuditLogModel).order_by(AuditLogModel.id.desc()).limit(limit).all()
                return [
                    {
                        "id": r.id,
                        "actor_username": r.actor_username,
                        "actor_role": r.actor_role,
                        "action": r.action,
                        "target_resource": r.target_resource,
                        "details": r.details,
                        "created_at": r.created_at.isoformat(),
                    }
                    for r in rows
                ]

        with self._sqlite_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
