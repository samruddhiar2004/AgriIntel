"""FastAPI dependency injection for auth, repository, and analytical data store."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.app.core.config import settings
from backend.app.core.security import decode_access_token
from backend.app.db.repository import OperationalRepository
from backend.app.services.data_store import AgriDataStore

_bearer_scheme = HTTPBearer(auto_error=False)


@lru_cache(maxsize=1)
def get_repo() -> OperationalRepository:
    return OperationalRepository(settings)


@lru_cache(maxsize=1)
def get_store() -> AgriDataStore:
    return AgriDataStore(settings)


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    repo: OperationalRepository = Depends(get_repo),
) -> dict[str, Any]:
    if creds is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    payload = decode_access_token(creds.credentials)
    if not payload or "sub" not in payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
        )
    user = repo.get_user_by_username(str(payload["sub"]))
    if not user or not user["is_active"]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account disabled or missing.",
        )
    return user


def require_roles(*allowed_roles: str):
    def _checker(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        if user["role"] not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user['role']}' lacks permission. Required: {list(allowed_roles)}.",
            )
        return user

    return _checker
