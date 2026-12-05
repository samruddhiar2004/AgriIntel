"""Environment-driven configuration for AgriIntel ML pipelines.

Designed to run locally, on remote HPC clusters, or in Azure ML / Container Apps
without coupling to FastAPI or PostgreSQL.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class MLConfig:
    """Immutable configuration loaded from environment variables."""

    repo_root: Path
    raw_csv_path: Path
    processed_dir: Path
    artifacts_dir: Path
    mlflow_tracking_uri: str
    azure_storage_connection_string: str | None
    azure_blob_container: str | None
    irrigation_outlier_threshold_l_per_acre: float

    @classmethod
    def from_env(cls) -> "MLConfig":
        root = Path(os.getenv("AGRIINTEL_ROOT", _default_repo_root())).resolve()
        raw_csv = Path(
            os.getenv(
                "AGRIINTEL_RAW_CSV",
                root / "data" / "raw" / "HUB_FARMERS_DAILY_DATA.csv",
            )
        ).resolve()
        processed = Path(
            os.getenv("AGRIINTEL_PROCESSED_DIR", root / "data" / "processed")
        ).resolve()
        artifacts = Path(
            os.getenv("AGRIINTEL_ARTIFACTS_DIR", root / "data" / "artifacts")
        ).resolve()
        mlflow_uri = os.getenv(
            "MLFLOW_TRACKING_URI", (root / "mlruns").resolve().as_uri()
        )
        return cls(
            repo_root=root,
            raw_csv_path=raw_csv,
            processed_dir=processed,
            artifacts_dir=artifacts,
            mlflow_tracking_uri=mlflow_uri,
            azure_storage_connection_string=os.getenv(
                "AZURE_STORAGE_CONNECTION_STRING"
            ),
            azure_blob_container=os.getenv("AZURE_BLOB_CONTAINER"),
            irrigation_outlier_threshold_l_per_acre=float(
                os.getenv("AGRIINTEL_IRRIGATION_OUTLIER_THRESHOLD", "1500000.0")
            ),
        )

    def ensure_output_dirs(self) -> None:
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
