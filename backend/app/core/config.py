"""Environment-driven configuration for AgriIntel FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _default_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent.parent


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_version: str
    repo_root: Path
    processed_dir: Path
    artifacts_dir: Path
    database_url: str
    sqlite_fallback_path: Path
    jwt_secret_key: str
    jwt_algorithm: str
    jwt_expire_minutes: int
    cors_origins: tuple[str, ...]

    @classmethod
    def from_env(cls) -> "Settings":
        root = Path(os.getenv("AGRIINTEL_ROOT", _default_root())).resolve()
        processed = Path(
            os.getenv("AGRIINTEL_PROCESSED_DIR", root / "data" / "processed")
        ).resolve()
        artifacts = Path(
            os.getenv("AGRIINTEL_ARTIFACTS_DIR", root / "data" / "artifacts")
        ).resolve()
        sqlite_path = Path(
            os.getenv("AGRIINTEL_SQLITE_DB", root / "data" / "agriintel_app.db")
        ).resolve()
        raw_origins = os.getenv(
            "AGRIINTEL_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
        )
        origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())
        return cls(
            app_name="AgriIntel Decision Support API",
            app_version="0.8.0",
            repo_root=root,
            processed_dir=processed,
            artifacts_dir=artifacts,
            database_url=os.getenv(
                "DATABASE_URL",
                "postgresql+psycopg2://postgres:postgres@localhost:5432/agriintel",
            ),
            sqlite_fallback_path=sqlite_path,
            jwt_secret_key=os.getenv(
                "JWT_SECRET_KEY", "agriintel-local-dev-secret-key-change-in-prod"
            ),
            jwt_algorithm=os.getenv("JWT_ALGORITHM", "HS256"),
            jwt_expire_minutes=int(os.getenv("JWT_EXPIRE_MINUTES", "120")),
            cors_origins=origins,
        )


settings = Settings.from_env()
