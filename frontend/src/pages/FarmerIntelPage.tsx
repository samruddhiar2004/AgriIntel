import React, { useEffect, useState } from "react";
import { apiFetch } from "../api/client";
import { PlotlyChart } from "../components/PlotlyChart";
import { Card, ErrorState, InfoBanner, KpiCard, LoadingState, ProvenanceBadge } from "../components/UI";
import { useApp } from "../context/AppContext";

export const FarmerIntelPage: React.FC = () => {
  const { filters, selectFarmer } = useApp();
  const [benchmarks, setBenchmarks] = useState<any>(null);
  const [farmerDetail, setFarmerDetail] = useState<any>(null);
  const [history, setHistory] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    const reqs: Promise<any>[] = [apiFetch("/api/v1/farmers/benchmarks")];
    if (filters.selectedFarmerId) {
      reqs.push(apiFetch(`/api/v1/farmers/${encodeURIComponent(filters.selectedFarmerId)}`));
      reqs.push(apiFetch(`/api/v1/farmers/${encodeURIComponent(filters.selectedFarmerId)}/history?limit=180`));
    }
    Promise.all(reqs)
      .then(([bm, fd, hist]) => {
        setBenchmarks(bm);
        setFarmerDetail(fd ?? null);
        setHistory(hist ?? null);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, [filters.selectedFarmerId]);

  if (loading) return <LoadingState />;
  if (error) return <ErrorState message={error} />;
  if (!benchmarks) return null;

  const clusters = benchmarks.cluster_summary?.clusters || [];
  const talukas = benchmarks.regional_benchmarks?.by_taluka || [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Module 03 — Farmer Intelligence</h1>
        <p className="text-xs text-slate-500 mt-0.5">
          Equal-farmer-weighted segmentation (K=3), top-5 peer matching, and Taluka/District practice benchmarks. Select any Farmer_ID in the header for Level 1 deep-dive.
        </p>
      </div>

      <InfoBanner
        title="Governance Rule"
        message={benchmarks.cluster_summary?.governance_note || "No farmer performance rankings are computed because actual yield is absent."}
      />

      {/* Level 1 Individual Farmer Profile */}
      {farmerDetail && (
        <div className="space-y-4">
          <Card
            title={`Level 1 Farmer Profile · ${farmerDetail.profile.farmer_id}`}
            subtitle={`${farmerDetail.profile.district} District · ${farmerDetail.profile.taluka} Taluka · ${farmerDetail.profile.sugar_factory}`}
            badge={<ProvenanceBadge kind="observed" />}
            className="border-emerald-300"
          >
            <div className="grid grid-cols-2 md:grid-cols-6 gap-3 text-xs">
              <div><span className="text-slate-500 block">Segment</span><strong>{farmerDetail.profile.cluster_label}</strong></div>
              <div><span className="text-slate-500 block">Plots / Area</span><strong>{farmerDetail.profile.plot_count} / {farmerDetail.profile.total_farm_area_acre} ac</strong></div>
              <div><span className="text-slate-500 block">Obs / Sat Passes</span><strong>{farmerDetail.profile.observation_count} / {farmerDetail.profile.satellite_obs_count}</strong></div>
              <div><span className="text-slate-500 block">Irrig / 100d</span><strong>{farmerDetail.profile.irrigation_events_per_100d}</strong></div>
              <div><span className="text-slate-500 block">Fert / 100d</span><strong>{farmerDetail.profile.fertilizer_events_per_100d} ({farmerDetail.profile.total_n_kg} kg N)</strong></div>
              <div><span className="text-slate-500 block">Soil Lab</span><strong>{farmerDetail.profile.soil_lab_available ? "Available" : "Missing"}</strong></div>
            </div>
          </Card>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card title="Top-5 Similar Peer Farmers" subtitle="Standardized 11-feature agro-climatic & practice distance (click to inspect peer)">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-50 border-b text-slate-600">
                  <tr>
                    <th className="py-2 px-2">Peer Farmer ID</th>
                    <th className="py-2 px-2">District / Taluka</th>
                    <th className="py-2 px-2">Similarity</th>
                    <th className="py-2 px-2">Mean NDVI</th>
                    <th className="py-2 px-2">Reasons</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {(farmerDetail.profile.similar_farmers || []).map((p: any) => (
                    <tr key={p.peer_farmer_id} onClick={() => selectFarmer(p.peer_farmer_id)} className="hover:bg-emerald-50 cursor-pointer">
                      <td className="py-2 px-2 font-mono text-blue-700">{p.peer_farmer_id.slice(0, 14)}…</td>
                      <td className="py-2 px-2">{p.district} / {p.taluka}</td>
                      <td className="py-2 px-2 font-semibold">{(p.similarity_score * 100).toFixed(1)}%</td>
                      <td className="py-2 px-2">{p.mean_observed_ndvi ?? "N/A"}</td>
                      <td className="py-2 px-2 text-slate-500">{(p.match_reasons || []).join(", ")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>

            {history && (
              <Card title="Farmer Telemetry & Irrigation History" subtitle={`Showing latest ${history.returned_rows} of ${history.total_matching_rows} observations`} badge={<ProvenanceBadge kind="observed" />}>
                <PlotlyChart
                  data={[
                    {
                      x: history.records.map((r: any) => r.date),
                      y: history.records.map((r: any) => r.t_max),
                      type: "scatter",
                      mode: "lines",
                      name: "T_max (°C)",
                      line: { color: "#dc2626", width: 1.5 },
                    },
                    {
                      x: history.records.map((r: any) => r.date),
                      y: history.records.map((r: any) => r.sm_min1),
                      type: "scatter",
                      mode: "lines",
                      name: "Soil Moisture 1 (%)",
                      yaxis: "y2",
                      line: { color: "#0284c7", width: 1.5 },
                    },
                  ]}
                  layout={{
                    yaxis: { title: { text: "T_max (°C)" } },
                    yaxis2: { title: { text: "Soil Moisture (%)" }, overlaying: "y", side: "right" },
                    legend: { orientation: "h", y: 1.15 },
                  }}
                />
              </Card>
            )}
          </div>
        </div>
      )}

      {/* Level 2 Clusters & Taluka Benchmarks */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {clusters.map((c: any) => (
          <KpiCard
            key={c.cluster_id}
            label={`Segment ${c.cluster_id} (${c.farmer_count} Farmers)`}
            value={c.mean_observed_ndvi ?? "N/A"}
            sublabel={`${c.cluster_label} · ${c.plot_count} plots`}
            tone={c.cluster_id === 0 ? "emerald" : c.cluster_id === 1 ? "blue" : "amber"}
          />
        ))}
      </div>

      <Card title="Taluka-Wise Agro-Management Benchmarks (All 20 Talukas)" subtitle={`Village note: ${benchmarks.regional_benchmarks?.by_village_populated_only?.note}`}>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 border-b text-slate-600">
              <tr>
                <th className="py-2 px-2">Taluka</th>
                <th className="py-2 px-2">Farmers</th>
                <th className="py-2 px-2">Plots</th>
                <th className="py-2 px-2">Obs Count</th>
                <th className="py-2 px-2">Mean NDVI</th>
                <th className="py-2 px-2">Irrig / 100d</th>
                <th className="py-2 px-2">Fert / 100d</th>
                <th className="py-2 px-2">Dominant Segment</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {talukas.map((t: any) => (
                <tr key={t.taluka} className="hover:bg-slate-50">
                  <td className="py-2 px-2 font-semibold">{t.taluka}</td>
                  <td className="py-2 px-2">{t.farmer_count}</td>
                  <td className="py-2 px-2">{t.plot_count}</td>
                  <td className="py-2 px-2">{t.observation_count.toLocaleString()}</td>
                  <td className="py-2 px-2 font-mono">{t.farmer_mean_ndvi ?? "N/A"}</td>
                  <td className="py-2 px-2">{t.farmer_mean_irrig_events_100d}</td>
                  <td className="py-2 px-2">{t.farmer_mean_fert_events_100d}</td>
                  <td className="py-2 px-2 text-slate-600">{t.dominant_cluster}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
};
