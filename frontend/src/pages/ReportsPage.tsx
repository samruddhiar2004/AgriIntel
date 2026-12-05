import React, { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { apiFetch } from "../api/client";
import { Card, ErrorState, KpiCard, LoadingState } from "../components/UI";

export const ReportsPage: React.FC = () => {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    apiFetch("/api/v1/reports/analytics")
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  const downloadJson = () => {
    if (!data) return;
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "agriintel_analytics_report.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  if (loading) return <LoadingState />;
  if (error) return <ErrorState message={error} />;
  if (!data) return null;

  const q = data.data_quality?.summary || {};
  const two = data.eda?.two_level_metrics || {};

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Reports &amp; Analytics</h1>
          <p className="text-xs text-slate-500 mt-0.5">
            Audited Phase 1 conservation metrics, two-level EDA summaries, and exportable population analytics.
          </p>
        </div>
        <button
          onClick={downloadJson}
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-emerald-700 hover:bg-emerald-800 text-white text-xs font-semibold"
        >
          <Download className="w-4 h-4" />
          Export JSON Report
        </button>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <KpiCard label="Raw Rows Conserved" value={q.raw_rows_read?.toLocaleString()} sublabel={`${q.farm_plot_daily_rows?.toLocaleString()} farm + ${q.weather_station_rows} station`} tone="emerald" />
        <KpiCard label="Plot-Date Collisions" value={q.duplicate_plot_date_collisions} sublabel={`${q.multi_plot_farmer_count} multi-plot farmers resolved`} tone="blue" />
        <KpiCard label="Sensor / Outlier Flags" value={(q.sensor_st_zero_flagged || 0) + (q.irrigation_outlier_flagged || 0)} sublabel={`${q.irrigation_outlier_flagged} irrigation >1.5M L/ac`} tone="amber" />
        <KpiCard label="Non-Sugarcane Pest Noise" value={q.non_sugarcane_pest_flagged} sublabel={`${q.valid_sugarcane_pest_alerts} valid sugarcane alerts`} tone="rose" />
      </div>

      <Card title="Observation-Weighted vs Farmer-Weighted Summary Comparison" subtitle="Demonstrating why daily observations are aggregated per farmer before population averaging">
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 border-b text-slate-600">
              <tr>
                <th className="py-2 px-2">Metric</th>
                <th className="py-2 px-2">Obs Count</th>
                <th className="py-2 px-2">Obs-Weighted Mean</th>
                <th className="py-2 px-2">Contributing Farmers</th>
                <th className="py-2 px-2">Farmer-Weighted Mean</th>
                <th className="py-2 px-2">Farmer Median</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {Object.entries(two).map(([k, v]: [string, any]) => (
                <tr key={k} className="hover:bg-slate-50">
                  <td className="py-2 px-2 font-mono font-semibold">{k}</td>
                  <td className="py-2 px-2">{v.observation_level?.n?.toLocaleString()}</td>
                  <td className="py-2 px-2">{v.observation_level?.mean ?? "—"}</td>
                  <td className="py-2 px-2">{v.farmer_level?.contributing_farmers}</td>
                  <td className="py-2 px-2 font-semibold text-emerald-800">{v.farmer_level?.mean ?? "—"}</td>
                  <td className="py-2 px-2">{v.farmer_level?.median ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
};
