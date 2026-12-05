import React, { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { apiFetch } from "../api/client";
import { PlotlyChart } from "../components/PlotlyChart";
import { Card, ErrorState, InfoBanner, KpiCard, LoadingState, ProvenanceBadge } from "../components/UI";
import { useApp } from "../context/AppContext";

export const DashboardPage: React.FC = () => {
  const { filters, selectFarmer } = useApp();
  const navigate = useNavigate();
  const [data, setData] = useState<any>(null);
  const [farmerBundle, setFarmerBundle] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    const params = new URLSearchParams();
    if (filters.district) params.set("district", filters.district);
    if (filters.taluka) params.set("taluka", filters.taluka);

    const reqs: Promise<any>[] = [apiFetch(`/api/v1/reports/dashboard?${params.toString()}`)];
    if (filters.selectedFarmerId) {
      reqs.push(apiFetch(`/api/v1/farmers/${encodeURIComponent(filters.selectedFarmerId)}`));
    }

    Promise.all(reqs)
      .then(([dash, fRes]) => {
        setData(dash);
        setFarmerBundle(fRes ?? null);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, [filters.district, filters.taluka, filters.selectedFarmerId]);

  if (loading) return <LoadingState />;
  if (error) return <ErrorState message={error} />;
  if (!data) return null;

  const months = data.monthly_timeline || [];
  const districts = data.spatial_by_district || [];
  const pestEntries = Object.entries(data.pest_family_counts || {}) as [string, number][];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-bold text-slate-900">AgriIntel Executive Dashboard</h1>
          <p className="text-xs text-slate-500 mt-0.5">
            Population-weighted agricultural intelligence (Level 2) with drill-down to individual farmer profiles (Level 1).
          </p>
        </div>
        <div className="flex gap-1.5">
          <ProvenanceBadge kind="observed" />
          <ProvenanceBadge kind="predictive" />
          <ProvenanceBadge kind="rule" />
        </div>
      </div>

      {/* Level 1 Drill-Down Spotlight when Farmer Selected */}
      {farmerBundle && (
        <Card
          title={`Level 1 Spotlight · Farmer ${farmerBundle.profile.farmer_id}`}
          subtitle={`${farmerBundle.profile.district} District · ${farmerBundle.profile.taluka} Taluka · ${farmerBundle.profile.cluster_label}`}
          badge={
            <div className="flex gap-2">
              <button
                onClick={() => navigate("/farmer-intel")}
                className="text-xs px-2.5 py-1 rounded-lg bg-emerald-600 text-white font-medium hover:bg-emerald-700"
              >
                Full Profile
              </button>
              <button
                onClick={() => selectFarmer("")}
                className="text-xs px-2.5 py-1 rounded-lg bg-slate-100 text-slate-700 font-medium hover:bg-slate-200"
              >
                Back to All-Farmer
              </button>
            </div>
          }
          className="border-blue-200 bg-blue-50/20"
        >
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-xs">
            <div><span className="text-slate-500 block">Plots / Obs</span><strong>{farmerBundle.profile.plot_count} / {farmerBundle.profile.observation_count}</strong></div>
            <div><span className="text-slate-500 block">Mean Observed NDVI</span><strong>{farmerBundle.profile.mean_observed_ndvi ?? "No Satellite Data"}</strong></div>
            <div><span className="text-slate-500 block">7d Pest Risk</span><strong>{farmerBundle.risk_summary ? `${(farmerBundle.risk_summary.max_pest_risk_prob_7d * 100).toFixed(1)}%` : "N/A"}</strong></div>
            <div><span className="text-slate-500 block">7d Stress Risk</span><strong>{farmerBundle.risk_summary ? `${(farmerBundle.risk_summary.max_stress_risk_prob_7d * 100).toFixed(1)}%` : "N/A"}</strong></div>
            <div><span className="text-slate-500 block">Est. Irrigation CATE</span><strong>{farmerBundle.causal_cate?.c1_mean_cate_ndmi ?? "N/A"}</strong></div>
          </div>
        </Card>
      )}

      {/* Level 2 Population KPIs (Farmer, Plot, Obs strictly separated) */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <KpiCard
          label="Farmers / Plots"
          value={`${data.scope.farmer_count} / ${data.scope.plot_count}`}
          sublabel={`${data.scope.observation_count.toLocaleString()} daily plot observations`}
          tone="emerald"
        />
        <KpiCard
          label="Farmer Mean NDVI"
          value={data.kpis.farmer_mean_ndvi ?? "—"}
          sublabel={`Observed across ${data.kpis.ndvi_contributing_farmers} farmers`}
          tone="emerald"
        />
        <KpiCard
          label="High 7d Moisture/Heat Risk"
          value={data.kpis.high_stress_risk_farmers}
          sublabel={`${data.kpis.anomalous_crop_plots} plots with observed canopy stress`}
          tone="amber"
        />
        <KpiCard
          label="High-Priority Advisories"
          value={data.kpis.high_priority_recommendations}
          sublabel={`${data.kpis.agronomist_reviewed_count} agronomist-reviewed`}
          tone="rose"
        />
      </div>

      <InfoBanner
        title="Scientific Data Policy"
        message="Actual harvest yield columns are empty in the source dataset (Target_Yield_MT_Acre is constant at 100). All analytics distinguish farmer counts from observation counts, and missing satellite passes are never fabricated."
      />

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="Monthly Cohort Vegetation (NDVI) & Pest Alerts" subtitle="Observed satellite mean NDVI vs monthly valid sugarcane pest alerts" badge={<ProvenanceBadge kind="observed" />}>
          <PlotlyChart
            data={[
              {
                x: months.map((m: any) => m.month),
                y: months.map((m: any) => m.obs_mean_ndvi),
                type: "scatter",
                mode: "lines+markers",
                name: "Mean NDVI",
                line: { color: "#15803d", width: 2.5 },
              },
              {
                x: months.map((m: any) => m.month),
                y: months.map((m: any) => m.valid_sugarcane_pest_alerts),
                type: "bar",
                name: "Pest Alerts",
                yaxis: "y2",
                marker: { color: "rgba(217,119,6,0.45)" },
              },
            ]}
            layout={{
              yaxis: { title: { text: "Mean NDVI" }, range: [0.2, 0.8] },
              yaxis2: { title: { text: "Pest Alerts" }, overlaying: "y", side: "right" },
              legend: { orientation: "h", y: 1.15 },
            }}
          />
        </Card>

        <Card title="District Farmer Coverage & Mean NDVI" subtitle="Farmer counts and farmer-weighted observed NDVI across 14 districts" badge={<ProvenanceBadge kind="observed" />}>
          <PlotlyChart
            data={[
              {
                x: districts.map((d: any) => d.district),
                y: districts.map((d: any) => d.farmer_count),
                type: "bar",
                name: "Farmers",
                marker: { color: "#0f766e" },
              },
              {
                x: districts.map((d: any) => d.district),
                y: districts.map((d: any) => d.farmer_mean_ndvi),
                type: "scatter",
                mode: "lines+markers",
                name: "Farmer Mean NDVI",
                yaxis: "y2",
                line: { color: "#1d4ed8", width: 2 },
              },
            ]}
            layout={{
              xaxis: { tickangle: -30 },
              yaxis: { title: { text: "Farmers" } },
              yaxis2: { title: { text: "Mean NDVI" }, overlaying: "y", side: "right", range: [0.2, 0.8] },
              legend: { orientation: "h", y: 1.15 },
              margin: { t: 36, r: 52, b: 80, l: 50 },
            }}
          />
        </Card>

        <Card title="Valid Sugarcane Pest Alert Families (n=4,556)" subtitle="Excludes 32 non-sugarcane fruit-crop alert rows flagged in Phase 1" badge={<ProvenanceBadge kind="observed" />}>
          <PlotlyChart
            data={[
              {
                x: pestEntries.map(([, c]) => c).reverse(),
                y: pestEntries.map(([k]) => k).reverse(),
                type: "bar",
                orientation: "h",
                marker: { color: "#b45309" },
              },
            ]}
            layout={{ margin: { t: 20, r: 20, b: 40, l: 160 } }}
          />
        </Card>

        <Card title="Farmer Agro-Management Segments (K=3)" subtitle="Descriptive K-Means archetypes across 204 farmers" badge={<ProvenanceBadge kind="predictive" label="Unsupervised ML" />}>
          <PlotlyChart
            data={[
              {
                labels: (data.cluster_distribution || []).map((c: any) => c.cluster_label),
                values: (data.cluster_distribution || []).map((c: any) => c.farmer_count),
                type: "pie",
                hole: 0.45,
                marker: { colors: ["#15803d", "#0284c7", "#d97706"] },
              },
            ]}
            layout={{ margin: { t: 20, r: 20, b: 20, l: 20 } }}
          />
        </Card>
      </div>
    </div>
  );
};
