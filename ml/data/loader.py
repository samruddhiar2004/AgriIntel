"""Curated dataset loaders with strict PII-leakage protection."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Any

from ml.config import MLConfig

FORBIDDEN_PII_FIELDS: frozenset[str] = frozenset(
    {
        "farmer_name",
        "Farmer_Name",
        "mobile_number",
        "Mobile_Number",
        "mobile_number_raw",
        "latitude_raw",
        "longitude_raw",
        "Latitude",
        "Longitude",
    }
)


def assert_no_pii_columns(columns: list[str] | set[str]) -> None:
    """Raise ValueError if any sensitive PII column appears in analytical columns."""
    leaked = sorted(set(columns) & FORBIDDEN_PII_FIELDS)
    if leaked:
        raise ValueError(f"PII columns detected in analytical dataset: {leaked}")


def load_dim_farmers(config: MLConfig | None = None) -> list[dict[str, Any]]:
    cfg = config or MLConfig.from_env()
    path = cfg.processed_dir / "dim_farmers.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data:
        assert_no_pii_columns(list(data[0].keys()))
    return data


def load_dim_plots(config: MLConfig | None = None) -> list[dict[str, Any]]:
    cfg = config or MLConfig.from_env()
    path = cfg.processed_dir / "dim_plots.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data:
        assert_no_pii_columns(list(data[0].keys()))
    return data


def iter_curated_plot_daily(
    config: MLConfig | None = None,
    farmer_id: str | None = None,
    plot_id: str | None = None,
) -> list[dict[str, str]]:
    """Read curated farm plot-daily rows (optionally filtered) with PII check."""
    cfg = config or MLConfig.from_env()
    path: Path = cfg.processed_dir / "curated_plot_daily.csv.gz"
    rows: list[dict[str, str]] = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames:
            assert_no_pii_columns(list(reader.fieldnames))
        for row in reader:
            if farmer_id is not None and row["farmer_id"] != farmer_id:
                continue
            if plot_id is not None and row["plot_id"] != plot_id:
                continue
            rows.append(row)
    return rows
