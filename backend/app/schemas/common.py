"""Request and response Pydantic schemas for AgriIntel APIs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    full_name: str
    role: str


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    full_name: str = Field(..., min_length=2, max_length=128)
    role: Literal["admin", "agronomist", "analyst"]
    password: str = Field(..., min_length=6, max_length=128)


class UserPublic(BaseModel):
    id: int
    username: str
    full_name: str
    role: str
    is_active: bool
    created_at: str


class AgronomistReviewRequest(BaseModel):
    review_status: Literal["APPROVED", "MODIFIED", "REJECTED", "PENDING_REVIEW"]
    agronomist_notes: str | None = Field(default=None, max_length=2000)
    modified_action: str | None = Field(default=None, max_length=2000)


class AgronomistReviewResponse(BaseModel):
    farmer_id: str
    review_status: str
    agronomist_notes: str | None = None
    modified_action: str | None = None
    reviewed_by: str | None = None
    reviewed_at: str | None = None


class WhatIfRequest(BaseModel):
    farmer_id: str | None = None
    experiment_id: Literal[
        "C1_irrigation_to_ndmi",
        "C2_nitrogen_to_ndvi",
        "C3_irrigation_to_pest_exploratory",
    ] = "C1_irrigation_to_ndmi"
    growth_stage: Literal[
        "Germination", "Tillering", "Grand Growth", "Ripening & Maturity"
    ] = "Grand Growth"
    baseline_ndvi: float = Field(default=0.48, ge=0.0, le=1.0)
    baseline_ndmi: float = Field(default=0.18, ge=-1.0, le=1.0)
    baseline_sm_min1: float = Field(default=52.0, ge=0.0, le=100.0)


class PaginatedFarmersResponse(BaseModel):
    total_farmers: int
    total_plots_in_filter: int
    total_observations_in_filter: int
    page: int
    page_size: int
    items: list[dict[str, Any]]
