import React, { useEffect, useState } from "react";
import { apiFetch } from "../api/client";
import { PlotlyChart } from "../components/PlotlyChart";
import { Card, ErrorState, InfoBanner, KpiCard, LoadingState, PriorityBadge, ProvenanceBadge } from "../components/UI";
import { useApp } from "../context/AppContext";

export const PredictivePage: React.FC = () => {
  const { filters, selectFarmer } = useApp();
  const [overview, setOverview] = useState<any>(null);
  const [highRisk, setHighRisk] = useState<any>(null);
  const [farmerPred, setFarmerPred] = useState<any>(null);
  const [taskKey, setTaskKey] = useState<"P3_weather_moisture_stress_7d" | "P1_pest_alert_7d">("P3_weather_moisture_stress_7d");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    const reqs: Promise<any>[] = [
      apiFetch("/api/v1/predictive/overview"),
      apiFetch(`/api/v1/predictive/high-risk?risk_type=${taskKey === "P1_pest_alert_7d" ? "pest" : "stress"}&limit=15`),
    ];
    if (filters.selectedFarmerId) {
      reqs.push(apiFetch(`/api/v1/predictive/farmers/${encodeURIComponent(filters.selectedFarmerId)}`));
    }
    Promise.all(reqs)
      .then(([ov, hr, fp]) => {
        setOverview(ov);
        setHighRisk(hr);
        setFarmerPred(fp ?? null);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, [taskKey, filters.selectedFarmerId]);

  if (loading) return <LoadingState />;
  if (error) return <ErrorState message={error} />;
  if (!overview) return null;

  const task = overview[taskKey];
  const lb = task?.leaderboard || [];
  const shapTop = task?.global_shap_top15 || [];
  const anomDistricts = overview.P4_anomaly_detection?.by_district || [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Module 01 — Predictive Intelligence</h1>
          <p className="text-xs text-slate-500 mt-0.5">
            Leakage-free 7-day risk forecasting, dual validation (Chronological + Farmer-Grouped CV), Isolation Forest anomalies, and SHAP explanations.
          </p>
        </div>
        <div className="flex gap-2 text-xs">
          <button
            onClick={() => setTaskKey("P3_weather_moisture_stress_7d")}
            className={`px-3 py-1.5 rounded-lg font-medium border ${taskKey === "P3_weather_moisture_stress_7d" ? "bg-emerald-700 text-white border-emerald-700" : "bg-white text-slate-700 border-slate-300"}`}
          >
            P3: Weather/Moisture Stress (7d)
          </button>
          <button
            onClick={() => setTaskKey("P1_pest_alert_7d")}
            className={`px-3 py-1.5 rounded-lg font-medium border ${taskKey === "P1_pest_alert_7d" ? "bg-emerald-700 text-white border-emerald-700" : "bg-white text-slate-700 border-slate-300"}`}
          >
            P1: Pest Alert Propensity (7d)
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <KpiCard label="Task Cohort" value={`${task.n_farmers} Farmers`} sublabel={`${task.n_rows.toLocaleString()} plot-days`} tone="blue" />
        <KpiCard label="Selected Tree Model" value={task.best_tree_model} sublabel={`Chrono cutoff ${task.chrono_cutoff_date}`} tone="emerald" />
        <KpiCard label="Base Positive Rate" value={`${(task.positive_rate * 100).toFixed(1)}%`} sublabel="Zero Pest_name leakage" tone="amber" />
        <KpiCard label="Isolation Forest Anomalies" value={overview.P4_anomaly_detection.anomaly_count} sublabel={`${(overview.P4_anomaly_detection.anomaly_rate * 100).toFixed(2)}% of active days`} tone="rose" />
      </div>

      {taskKey === "P1_pest_alert_7d" && (
        <InfoBanner
          title="Label Quality Caveat"
          message="Pest_Risk in raw data maps 100% deterministically to Pest_name (excluded from features). P1 predicts alert-trigger propensity among active alert-covered farms (2026-01 onward), and chronological holdout (0.6086 ROC-AUC) reflects monsoon regime shift vs dry-season training."
        />
      )}

      {/* Level 1 Farmer Predictions & Local SHAP */}
      {farmerPred && (
        <Card
          title={`Level 1 Farmer Risk & Local SHAP · ${farmerPred.farmer_id}`}
          subtitle={farmerPred.caveat}
          badge={<ProvenanceBadge kind="predictive" />}
          className="border-blue-200"
        >
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {(farmerPred.plot_predictions || []).map((p: any) => (
              <div key={p.plot_id} className="border border-slate-200 rounded-lg p-4 bg-slate-50/50 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-sm text-slate-800">{p.plot_id} ({p.canonical_growth_stage})</span>
                  <span className="text-xs text-slate-500">Latest: {p.latest_date}</span>
                </div>
                <div className="grid grid-cols-2 gap-3 text-xs">
                  <div className="bg-white p-2.5 rounded border border-slate-200">
                    <span className="text-slate-500 block">7d Pest Alert Risk</span>
                    <div className="flex items-center gap-2 mt-1">
                      <strong className="text-base">{(p.pest_alert_risk_prob_7d * 100).toFixed(1)}%</strong>
                      <PriorityBadge priority={p.pest_risk_tier} />
                    </div>
                    <span className="text-[11px] text-slate-400">Confidence: {p.pest_prediction_confidence}</span>
                  </div>
                  <div className="bg-white p-2.5 rounded border border-slate-200">
                    <span className="text-slate-500 block">7d Moisture/Heat Stress</span>
                    <div className="flex items-center gap-2 mt-1">
                      <strong className="text-base">{(p.weather_moisture_stress_prob_7d * 100).toFixed(1)}%</strong>
                      <PriorityBadge priority={p.stress_risk_tier} />
                    </div>
                    <span className="text-[11px] text-slate-400">Anomaly days: {p.anomaly_days_observed}</span>
                  </div>
                </div>
                <div>
                  <p className="text-xs font-semibold text-slate-700 mb-1">Top Local SHAP Stress Drivers:</p>
                  <div className="flex flex-wrap gap-1.5">
                    {(p.top_stress_risk_drivers || []).map((d: any) => (
                      <span key={d.feature} className="text-[11px] px-2 py-0.5 rounded bg-white border border-slate-200 text-slate-700">
                        {d.feature}: <strong className={d.shap_value >= 0 ? "text-rose-700" : "text-emerald-700"}>{d.shap_value >= 0 ? `+${d.shap_value}` : d.shap_value}</strong>
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </Card>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="Model Comparison (ROC-AUC & PR-AUC)" subtitle="Chronological Holdout vs 5-Fold Farmer-Grouped CV" badge={<ProvenanceBadge kind="predictive" />}>
          <PlotlyChart
            data={[
              {
                x: lb.map((m: any) => m.model),
                y: lb.map((m: any) => m.farmer_grouped_cv.roc_auc),
                type: "bar",
                name: "Group-CV ROC-AUC",
                marker: { color: "#1d4ed8" },
              },
              {
                x: lb.map((m: any) => m.model),
                y: lb.map((m: any) => m.chronological_holdout.roc_auc),
                type: "bar",
                name: "Chronological ROC-AUC",
                marker: { color: "#0f766e" },
              },
              {
                x: lb.map((m: any) => m.model),
                y: lb.map((m: any) => m.farmer_grouped_cv.pr_auc),
                type: "bar",
                name: "Group-CV PR-AUC",
                marker: { color: "#d97706" },
              },
            ]}
            layout={{ barmode: "group", yaxis: { range: [0, 1] }, legend: { orientation: "h", y: 1.15 } }}
          />
        </Card>

        <Card title="Global SHAP Feature Importance (Top 15)" subtitle={`Mean |SHAP| on ${task.best_tree_model}`} badge={<ProvenanceBadge kind="predictive" />}>
          <PlotlyChart
            data={[
              {
                x: shapTop.map((s: any) => s.mean_abs_shap).reverse(),
                y: shapTop.map((s: any) => s.feature).reverse(),
                type: "bar",
                orientation: "h",
                marker: { color: "#15803d" },
              },
            ]}
            layout={{ margin: { t: 20, r: 20, b: 40, l: 170 } }}
          />
        </Card>

        <Card title="Isolation Forest Anomaly Rate by District" subtitle="Multivariate climate, moisture & canopy deviations" badge={<ProvenanceBadge kind="predictive" label="Unsupervised IF" />}>
          <PlotlyChart
            data={[
              {
                x: anomDistricts.map((d: any) => d.district),
                y: anomDistricts.map((d: any) => Number((d.anomaly_rate * 100).toFixed(2))),
                type: "bar",
                marker: { color: "#be123c" },
              },
            ]}
            layout={{ xaxis: { tickangle: -30 }, yaxis: { title: { text: "Anomaly Rate (%)" } }, margin: { t: 20, r: 20, b: 85, l: 55 } }}
          />
        </Card>

        <Card title="Highest Risk Farmers (Click to Drill Down)" subtitle="Sorted by latest predicted probability">
          <div className="overflow-x-auto max-h-80">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-600 border-b">
                <tr>
                  <th className="py-2 px-2">Farmer ID</th>
                  <th className="py-2 px-2">District</th>
                  <th className="py-2 px-2">Pest 7d</th>
                  <th className="py-2 px-2">Stress 7d</th>
                  <th className="py-2 px-2">Anom Days</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {(highRisk?.items || []).map((r: any) => (
                  <tr
                    key={r.farmer_id}
                    onClick={() => selectFarmer(r.farmer_id)}
                    className="hover:bg-emerald-50 cursor-pointer"
                  >
                    <td className="py-2 px-2 font-mono text-blue-700">{r.farmer_id.slice(0, 16)}…</td>
                    <td className="py-2 px-2">{r.district}</td>
                    <td className="py-2 px-2 font-semibold">{(r.max_pest_risk_prob_7d * 100).toFixed(1)}%</td>
                    <td className="py-2 px-2 font-semibold">{(r.max_stress_risk_prob_7d * 100).toFixed(1)}%</td>
                    <td className="py-2 px-2">{r.total_anomaly_days}</td>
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
