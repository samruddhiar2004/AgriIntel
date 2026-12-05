import React, { useEffect, useState } from "react";
import { apiFetch } from "../api/client";
import { PlotlyChart } from "../components/PlotlyChart";
import { Card, ErrorState, InfoBanner, KpiCard, LoadingState, ProvenanceBadge } from "../components/UI";
import { useApp } from "../context/AppContext";

export const CropIntelPage: React.FC = () => {
  const { filters, selectFarmer } = useApp();
  const [overview, setOverview] = useState<any>(null);
  const [selectedIndex, setSelectedIndex] = useState<string>("ndvi");
  const [selectedPlotId, setSelectedPlotId] = useState<string>("");
  const [plotTs, setPlotTs] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    apiFetch("/api/v1/crop/overview")
      .then((res: any) => {
        setOverview(res);
        if (!selectedPlotId && res.anomalous_plots?.length > 0) {
          setSelectedPlotId(res.anomalous_plots[0].plot_id);
        }
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (filters.selectedFarmerId) {
      apiFetch<any>(`/api/v1/crop/farmers/${encodeURIComponent(filters.selectedFarmerId)}`)
        .then((res) => {
          if (res.plots?.length > 0) setSelectedPlotId(res.plots[0].plot_id);
        })
        .catch(() => {});
    }
  }, [filters.selectedFarmerId]);

  useEffect(() => {
    if (!selectedPlotId) return;
    apiFetch(`/api/v1/crop/plots/${encodeURIComponent(selectedPlotId)}/timeseries?limit=365`)
      .then(setPlotTs)
      .catch(() => {});
  }, [selectedPlotId]);

  if (loading) return <LoadingState />;
  if (error) return <ErrorState message={error} />;
  if (!overview) return null;

  const summary = overview.summary;
  const comp = summary.measurement_completeness;
  const dapBins = summary.by_dap_bin || [];
  const stages = summary.by_stage || [];
  const indices: string[] = summary.vegetation_indices_tracked || [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Module 04 — Crop Intelligence</h1>
          <p className="text-xs text-slate-500 mt-0.5">
            Sugarcane Co 86032 phenological curves, 11 satellite vegetation indices, measurement completeness, and stage-peer anomaly flags.
          </p>
        </div>
        <select
          value={selectedIndex}
          onChange={(e) => setSelectedIndex(e.target.value)}
          className="border border-slate-300 rounded-lg px-3 py-1.5 text-xs bg-white font-semibold uppercase"
        >
          {indices.map((idx) => (
            <option key={idx} value={idx}>{idx.toUpperCase()}</option>
          ))}
        </select>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <KpiCard label="Observed Satellite Passes" value={comp.satellite_observed_days.toLocaleString()} sublabel={`${comp.satellite_missing_days.toLocaleString()} non-pass days`} tone="emerald" />
        <KpiCard label="Normal Plots" value={comp.plots_normal_observed} sublabel="Within same-stage peer bounds" tone="blue" />
        <KpiCard label="Anomalous Stress Plots" value={comp.plots_with_anomalous_stress} sublabel="Low NDVI/NDMI, high MSI, or sharp drop" tone="rose" />
        <KpiCard label="No Satellite Data Plots" value={comp.plots_with_no_satellite_data} sublabel="Explicitly uninterpolated" tone="amber" />
      </div>

      <InfoBanner
        title="Missing-Data Transparency"
        message="Satellite vegetation indices are populated on 12.33% of farm plot-days (physical revisit & cloud-free passes). Missing days are left null and never interpolated."
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title={`30-Day DAP Curve — ${selectedIndex.toUpperCase()}`} subtitle="Observed median, p25, and p75 across Day After Planting bins" badge={<ProvenanceBadge kind="observed" />}>
          <PlotlyChart
            data={[
              {
                x: dapBins.map((b: any) => b.dap_bin),
                y: dapBins.map((b: any) => b.indices[selectedIndex]?.p75),
                type: "scatter",
                mode: "lines",
                name: "75th pct",
                line: { color: "#94a3b8", dash: "dot" },
              },
              {
                x: dapBins.map((b: any) => b.dap_bin),
                y: dapBins.map((b: any) => b.indices[selectedIndex]?.median),
                type: "scatter",
                mode: "lines+markers",
                name: "Median",
                line: { color: "#15803d", width: 2.5 },
              },
              {
                x: dapBins.map((b: any) => b.dap_bin),
                y: dapBins.map((b: any) => b.indices[selectedIndex]?.p25),
                type: "scatter",
                mode: "lines",
                name: "25th pct",
                line: { color: "#94a3b8", dash: "dot" },
              },
            ]}
            layout={{ xaxis: { tickangle: -30 }, legend: { orientation: "h", y: 1.15 }, margin: { t: 36, r: 20, b: 70, l: 55 } }}
          />
        </Card>

        <Card title={`Growth Stage Profile — ${selectedIndex.toUpperCase()}`} subtitle="Mean observed index & satellite observation counts by stage" badge={<ProvenanceBadge kind="observed" />}>
          <PlotlyChart
            data={[
              {
                x: stages.map((s: any) => s.stage),
                y: stages.map((s: any) => s.indices[selectedIndex]?.mean),
                type: "bar",
                name: `Mean ${selectedIndex.toUpperCase()}`,
                marker: { color: "#0f766e" },
              },
            ]}
          />
        </Card>
      </div>

      {/* Plot Timeseries & Anomalous Plots Table */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="Plot-Level Observed Satellite & Moisture Timeline" subtitle={plotTs ? `${plotTs.plot_id} (${plotTs.plot_metadata.district}) · Nulls indicate non-pass days` : "Select a plot below"} badge={<ProvenanceBadge kind="observed" />}>
          {plotTs ? (
            <PlotlyChart
              data={[
                {
                  x: plotTs.timeseries.map((r: any) => r.date),
                  y: plotTs.timeseries.map((r: any) => r[selectedIndex]),
                  type: "scatter",
                  mode: "lines+markers",
                  connectgaps: false,
                  name: `${selectedIndex.toUpperCase()} (Observed)`,
                  marker: { color: "#15803d", size: 7 },
                },
                {
                  x: plotTs.timeseries.map((r: any) => r.date),
                  y: plotTs.timeseries.map((r: any) => (r.sensor_sm1_zero_flag ? null : r.sm_min1)),
                  type: "scatter",
                  mode: "lines",
                  name: "SM_min1 (%)",
                  yaxis: "y2",
                  line: { color: "rgba(2,132,199,0.5)", width: 1.3 },
                },
              ]}
              layout={{
                yaxis: { title: { text: selectedIndex.toUpperCase() } },
                yaxis2: { title: { text: "Soil Moisture (%)" }, overlaying: "y", side: "right" },
                legend: { orientation: "h", y: 1.15 },
              }}
            />
          ) : (
            <p className="text-xs text-slate-500 py-8">Select an anomalous or farmer plot to view its observed timeline.</p>
          )}
        </Card>

        <Card title={`Plots Flagged for Canopy Stress (${overview.anomalous_plots.length})`} subtitle="Click a row to inspect timeline & drill down into farmer">
          <div className="overflow-x-auto max-h-80">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 border-b text-slate-600">
                <tr>
                  <th className="py-2 px-2">Plot ID</th>
                  <th className="py-2 px-2">Stage</th>
                  <th className="py-2 px-2">NDVI</th>
                  <th className="py-2 px-2">NDMI</th>
                  <th className="py-2 px-2">Flags</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {overview.anomalous_plots.map((p: any) => (
                  <tr
                    key={p.plot_id}
                    onClick={() => { setSelectedPlotId(p.plot_id); selectFarmer(p.farmer_id); }}
                    className={`cursor-pointer hover:bg-rose-50 ${selectedPlotId === p.plot_id ? "bg-rose-50/70" : ""}`}
                  >
                    <td className="py-2 px-2 font-mono text-blue-700">{p.plot_id.slice(0, 18)}…</td>
                    <td className="py-2 px-2">{p.latest_stage}</td>
                    <td className="py-2 px-2 font-semibold">{p.latest_ndvi ?? "—"}</td>
                    <td className="py-2 px-2">{p.latest_ndmi ?? "—"}</td>
                    <td className="py-2 px-2 text-rose-700">{(p.anomaly_flags || []).join("; ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
    </div>
  );
};
