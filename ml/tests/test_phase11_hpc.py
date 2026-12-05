"""Unit tests for Phase 11 HPC Runner and Artifact Manifest."""

from __future__ import annotations

import json
from pathlib import Path

from ml.config import MLConfig
from ml.hpc.runner import build_artifact_manifest, execute_hpc_workflow


def test_hpc_dry_run_plan() -> None:
    plan = execute_hpc_workflow(
        stages=["preprocess", "eda", "predictive", "causal"],
        parallel_independent=True,
        max_workers=2,
        seed=42,
        dry_run=True,
    )
    assert plan["dry_run"] is True
    assert plan["seed"] == 42
    assert plan["stages_planned"] == ["preprocess", "eda", "predictive", "causal"]


def test_artifact_manifest_excludes_pii_and_computes_sha256(tmp_path: Path) -> None:
    proc = tmp_path / "processed"
    art = tmp_path / "artifacts"
    proc.mkdir()
    art.mkdir()
    (proc / "dim_farmers.json").write_text('[{"farmer_id": "F1"}]', encoding="utf-8")
    (proc / "farmer_pii_lookup.csv").write_text("farmer_id,farmer_name\nF1,Secret\n", encoding="utf-8")
    (art / "model.joblib").write_bytes(b"mock-model-bytes")

    cfg = MLConfig(
        repo_root=tmp_path,
        raw_csv_path=tmp_path / "raw.csv",
        processed_dir=proc,
        artifacts_dir=art,
        mlflow_tracking_uri="file:///tmp/mlruns",
        azure_storage_connection_string=None,
        azure_blob_container=None,
        irrigation_outlier_threshold_l_per_acre=1_500_000.0,
    )
    manifest = build_artifact_manifest(cfg, {"seed": 42})
    paths = [a["relative_path"] for a in manifest["artifacts"]]
    assert "dim_farmers.json" in paths
    assert "model.joblib" in paths
    assert "farmer_pii_lookup.csv" not in paths
    assert all(len(a["sha256"]) == 64 for a in manifest["artifacts"])
