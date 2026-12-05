"""Reproducible HPC CLI Runner & Artifact Manifest Generator for AgriIntel.

Runs locally, via SLURM/PBS on HPC clusters, or in containerized cloud jobs
without modifying application code or requiring FastAPI/PostgreSQL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml.config import MLConfig


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_artifact_manifest(config: MLConfig, run_metadata: dict[str, Any]) -> dict[str, Any]:
    """Generate SHA-256 manifest of all processed datasets and ML artifacts."""
    entries: list[dict[str, Any]] = []
    for root_label, base_dir in (
        ("processed", config.processed_dir),
        ("artifacts", config.artifacts_dir),
    ):
        if not base_dir.exists():
            continue
        for p in sorted(base_dir.rglob("*")):
            if not p.is_file():
                continue
            if p.name == "farmer_pii_lookup.csv":
                # Never include restricted PII lookup in portable HPC/cloud sync manifests
                continue
            rel = p.relative_to(base_dir).as_posix()
            entries.append({
                "store": root_label,
                "relative_path": rel,
                "size_bytes": p.stat().st_size,
                "sha256": _sha256_file(p),
            })

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "mlflow_tracking_uri": config.mlflow_tracking_uri,
        "run_metadata": run_metadata,
        "artifact_count": len(entries),
        "artifacts": entries,
    }
    manifest_path = config.artifacts_dir / "artifact_manifest.json"
    config.ensure_output_dirs()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _run_stage(stage: str, config_env: dict[str, str]) -> dict[str, Any]:
    """Execute a single named ML stage in a clean process context."""
    for k, v in config_env.items():
        os.environ[k] = v

    t0 = time.perf_counter()
    cfg = MLConfig.from_env()
    if stage == "preprocess":
        from ml.data.preprocess import run_phase1_pipeline
        run_phase1_pipeline(cfg)
    elif stage == "eda":
        from ml.eda.analyze import run_phase2_eda
        run_phase2_eda(cfg)
    elif stage == "predictive":
        from ml.predictive.train import run_phase3_predictive_pipeline
        run_phase3_predictive_pipeline(cfg)
    elif stage == "causal":
        from ml.causal.pipeline import run_phase4_causal_pipeline
        run_phase4_causal_pipeline(cfg)
    elif stage == "farmer":
        from ml.farmer.pipeline import run_phase5_farmer_pipeline
        run_phase5_farmer_pipeline(cfg)
    elif stage == "crop":
        from ml.crop.pipeline import run_phase6_crop_pipeline
        run_phase6_crop_pipeline(cfg)
    elif stage == "recommendations":
        from ml.recommendations.pipeline import run_phase7_recommendation_pipeline
        run_phase7_recommendation_pipeline(cfg)
    else:
        raise ValueError(f"Unknown stage: {stage}")

    elapsed = round(time.perf_counter() - t0, 2)
    return {"stage": stage, "status": "completed", "duration_sec": elapsed}


def execute_hpc_workflow(
    stages: list[str],
    parallel_independent: bool = True,
    max_workers: int = 4,
    seed: int = 42,
    dry_run: bool = False,
    config: MLConfig | None = None,
) -> dict[str, Any]:
    """Execute requested AgriIntel stages reproducibly (with optional parallelism)."""
    cfg = config or MLConfig.from_env()
    env_overrides = {
        "AGRIINTEL_ROOT": str(cfg.repo_root),
        "AGRIINTEL_RAW_CSV": str(cfg.raw_csv_path),
        "AGRIINTEL_PROCESSED_DIR": str(cfg.processed_dir),
        "AGRIINTEL_ARTIFACTS_DIR": str(cfg.artifacts_dir),
        "MLFLOW_TRACKING_URI": cfg.mlflow_tracking_uri,
        "PYTHONHASHSEED": str(seed),
    }

    if dry_run:
        plan = {
            "dry_run": True,
            "seed": seed,
            "parallel_independent": parallel_independent,
            "max_workers": max_workers,
            "stages_planned": stages,
            "environment": env_overrides,
        }
        return plan

    results: list[dict[str, Any]] = []
    ordered_pre = [s for s in stages if s in ("preprocess", "eda")]
    independent = [s for s in stages if s in ("predictive", "causal", "farmer", "crop")]
    post = [s for s in stages if s == "recommendations"]

    for s in ordered_pre:
        results.append(_run_stage(s, env_overrides))

    if independent:
        if parallel_independent and len(independent) > 1:
            with ProcessPoolExecutor(max_workers=min(max_workers, len(independent))) as pool:
                futs = {pool.submit(_run_stage, s, env_overrides): s for s in independent}
                for fut in as_completed(futs):
                    results.append(fut.result())
        else:
            for s in independent:
                results.append(_run_stage(s, env_overrides))

    for s in post:
        results.append(_run_stage(s, env_overrides))

    manifest = build_artifact_manifest(
        cfg,
        run_metadata={
            "seed": seed,
            "parallel_independent": parallel_independent,
            "stage_results": results,
        },
    )
    return {
        "dry_run": False,
        "stage_results": results,
        "artifact_count": manifest["artifact_count"],
        "manifest_path": str(cfg.artifacts_dir / "artifact_manifest.json"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AgriIntel Reproducible HPC Training Runner")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "preprocess", "eda", "predictive", "causal", "farmer", "crop", "recommendations"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global deterministic seed.")
    parser.add_argument("--workers", type=int, default=4, help="Max parallel stage workers.")
    parser.add_argument("--sequential", action="store_true", help="Disable parallel independent stages.")
    parser.add_argument("--dry-run", action="store_true", help="Print execution plan without running.")
    parser.add_argument("--manifest-only", action="store_true", help="Rebuild artifact_manifest.json only.")
    args = parser.parse_args(argv)

    cfg = MLConfig.from_env()
    if args.manifest_only:
        m = build_artifact_manifest(cfg, {"mode": "manifest_only", "seed": args.seed})
        print(json.dumps({"artifact_count": m["artifact_count"], "manifest": str(cfg.artifacts_dir / "artifact_manifest.json")}, indent=2))
        return

    stages = (
        ["preprocess", "eda", "predictive", "causal", "farmer", "crop", "recommendations"]
        if args.stage == "all"
        else [args.stage]
    )
    out = execute_hpc_workflow(
        stages=stages,
        parallel_independent=not args.sequential,
        max_workers=args.workers,
        seed=args.seed,
        dry_run=args.dry_run,
        config=cfg,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
