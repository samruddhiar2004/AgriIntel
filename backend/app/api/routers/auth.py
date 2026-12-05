"""Authentication and User Management APIs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.deps import get_current_user, get_repo, require_roles
from backend.app.core.security import create_access_token, verify_password
from backend.app.db.repository import OperationalRepository
from backend.app.schemas.common import CreateUserRequest, LoginRequest, TokenResponse, UserPublic

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])


@router.post("/login", response_model=TokenResponse)
def login(
    payload: LoginRequest,
    repo: OperationalRepository = Depends(get_repo),
) -> TokenResponse:
    user = repo.get_user_by_username(payload.username)
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )
    token = create_access_token(subject=user["username"], role=user["role"])
    repo.add_audit_log(user["username"], user["role"], "LOGIN", "auth/login")
    return TokenResponse(
        access_token=token,
        username=user["username"],
        full_name=user["full_name"],
        role=user["role"],
    )


@router.get("/me", response_model=UserPublic)
def read_current_user(user: dict[str, Any] = Depends(get_current_user)) -> UserPublic:
    return UserPublic(
        id=user["id"],
        username=user["username"],
        full_name=user["full_name"],
        role=user["role"],
        is_active=user["is_active"],
        created_at=user["created_at"],
    )


@router.get("/users", response_model=list[UserPublic])
def list_users(
    _: dict[str, Any] = Depends(require_roles("admin")),
    repo: OperationalRepository = Depends(get_repo),
) -> list[UserPublic]:
    return [UserPublic(**u) for u in repo.list_users()]


@router.post("/users", response_model=UserPublic, status_code=201)
def create_user(
    payload: CreateUserRequest,
    admin_user: dict[str, Any] = Depends(require_roles("admin")),
    repo: OperationalRepository = Depends(get_repo),
) -> UserPublic:
    created = repo.create_user(
        username=payload.username,
        full_name=payload.full_name,
        role=payload.role,
        password=payload.password,
    )
    repo.add_audit_log(
        admin_user["username"],
        admin_user["role"],
        "CREATE_USER",
        f"user:{payload.username}",
        f"role={payload.role}",
    )
    return UserPublic(**created)
