"""Cached analytical data store reading curated Phase 1-7 artifacts (PII-free)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.core.config import Settings
from ml.data.loader import assert_no_pii_columns


class AgriDataStore:
    """Loads curated telemetry & Modules 01-05 artifacts into memory with fast filtering."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.quality_report = self._load_json(settings.processed_dir / "phase1_quality_report.json")
        self.eda_summary = self._load_json(settings.processed_dir / "eda_summary.json")
        self.dim_farmers = self._load_json(settings.processed_dir / "dim_farmers.json")
        self.dim_plots = self._load_json(settings.processed_dir / "dim_plots.json")

        self.predictive_summary = self._load_json(settings.artifacts_dir / "predictive" / "predictive_summary.json")
        self.plot_risks = self._load_json(settings.artifacts_dir / "predictive" / "plot_risk_summaries.json")
        self.farmer_risks = self._load_json(settings.artifacts_dir / "predictive" / "farmer_risk_summaries.json")

        self.causal_summary = self._load_json(settings.artifacts_dir / "causal" / "causal_summary.json")
        self.farmer_cates = self._load_json(settings.artifacts_dir / "causal" / "farmer_cate_summaries.json")

        self.farmer_profiles = self._load_json(settings.artifacts_dir / "farmer" / "farmer_profiles.json")
        self.cluster_summary = self._load_json(settings.artifacts_dir / "farmer" / "cluster_summary.json")
        self.regional_benchmarks = self._load_json(settings.artifacts_dir / "farmer" / "regional_benchmarks.json")

        self.crop_summary = self._load_json(settings.artifacts_dir / "crop" / "crop_summary.json")
        self.plot_crop_conditions = self._load_json(settings.artifacts_dir / "crop" / "plot_crop_conditions.json")

        self.farmer_recommendations = self._load_json(settings.artifacts_dir / "recommendations" / "farmer_recommendations.json")
        self.population_triage = self._load_json(settings.artifacts_dir / "recommendations" / "population_triage.json")
        self.agronomic_rules = self._load_json(settings.artifacts_dir / "recommendations" / "agronomic_rules_catalog.json")

        # Fast lookup indices
        self.profiles_by_id = {f["farmer_id"]: f for f in self.farmer_profiles}
        self.farmer_risk_by_id = {f["farmer_id"]: f for f in self.farmer_risks}
        self.plot_risk_by_id = {p["plot_id"]: p for p in self.plot_risks}
        self.cate_by_farmer = {c["farmer_id"]: c for c in self.farmer_cates}
        self.crop_by_plot = {c["plot_id"]: c for c in self.plot_crop_conditions}
        self.rec_by_farmer = {r["farmer_id"]: r for r in self.farmer_recommendations}
        self.plots_by_id = {p["plot_id"]: p for p in self.dim_plots}

        # Curated daily DataFrame (strictly PII-free)
        pq = settings.processed_dir / "curated_plot_daily.parquet"
        if pq.exists():
            self.daily_df = pd.read_parquet(pq)
        else:
            self.daily_df = pd.read_csv(
                settings.processed_dir / "curated_plot_daily.csv.gz",
                compression="gzip",
                low_memory=False,
            )
        assert_no_pii_columns(self.daily_df.columns)

        # Available global filter metadata
        self.filter_options = {
            "districts": sorted({f["district"] for f in self.farmer_profiles if f.get("district")}),
            "talukas": sorted({f["taluka"] for f in self.farmer_profiles if f.get("taluka")}),
            "sugar_factories": sorted({f["sugar_factory"] for f in self.farmer_profiles if f.get("sugar_factory")}),
            "growth_stages": ["Germination", "Tillering", "Grand Growth", "Ripening & Maturity"],
            "date_min": str(self.daily_df["date"].min()),
            "date_max": str(self.daily_df["date"].max()),
            "crops": ["Sugarcane (Co 86032)"],
        }

    @staticmethod
    def _load_json(path: Path) -> Any:
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def filter_daily(
        self,
        farmer_id: str | None = None,
        plot_id: str | None = None,
        district: str | None = None,
        taluka: str | None = None,
        sugar_factory: str | None = None,
        growth_stage: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> pd.DataFrame:
        df = self.daily_df
        mask = pd.Series(True, index=df.index)
        if farmer_id:
            mask &= df["farmer_id"] == farmer_id
        if plot_id:
            mask &= df["plot_id"] == plot_id
        if district:
            mask &= df["district"] == district
        if taluka:
            mask &= df["taluka"] == taluka
        if sugar_factory:
            mask &= df["sugar_factory"] == sugar_factory
        if growth_stage:
            mask &= df["canonical_growth_stage"] == growth_stage
        if date_from:
            mask &= df["date"] >= date_from
        if date_to:
            mask &= df["date"] <= date_to
        return df.loc[mask]

    @staticmethod
    def df_records_safe(df: pd.DataFrame) -> list[dict[str, Any]]:
        """Convert DataFrame to JSON-safe records preserving NaN as None."""
        clean = df.replace({np.nan: None})
        return clean.to_dict(orient="records")
