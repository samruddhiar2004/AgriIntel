import React, { useEffect, useState } from "react";
import { apiFetch } from "../api/client";
import { Card, ErrorState, LoadingState, ProvenanceBadge } from "../components/UI";

export const ModelPerformancePage: React.FC = () => {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    apiFetch("/api/v1/reports/model-performance")
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <LoadingState />;
  if (error) return <ErrorState message={error} />;
  if (!data) return null;

  const pred = data.predictive_models || {};
  const causal = data.causal_experiments?.experiments || {};
  const kMetrics = data.farmer_clustering?.k_selection_metrics || [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Model Performance &amp; Validation Registry</h1>
        <p className="text-xs text-slate-500 mt-0.5">
          Consolidated MLflow-tracked evaluation across Predictive ML (P1–P4), Causal ML (C1–C3), and Farmer Clustering.
        </p>
      </div>

      {(["P3_weather_moisture_stress_7d", "P1_pest_alert_7d"] as const).map((tkey) => {
        const t = pred[tkey];
        if (!t) return null;
        return (
          <Card key={tkey} title={`${tkey} (n=${t.n_rows?.toLocaleString()}, ${t.n_farmers} farmers)`} subtitle={`Selected: ${t.best_tree_model} · Chrono cutoff: ${t.chrono_cutoff_date}`} badge={<ProvenanceBadge kind="predictive" />}>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-50 border-b text-slate-600">
                  <tr>
                    <th className="py-2 px-2">Model</th>
                    <th className="py-2 px-2">Chrono ROC-AUC</th>
                    <th className="py-2 px-2">Chrono PR-AUC</th>
                    <th className="py-2 px-2">Group-CV ROC-AUC</th>
                    <th className="py-2 px-2">Group-CV PR-AUC</th>
                    <th className="py-2 px-2">Group-CV Brier</th>
                    <th className="py-2 px-2">Group-CV ECE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {t.leaderboard.map((row: any) => (
                    <tr key={row.model} className={row.model === t.best_tree_model ? "bg-emerald-50/60 font-medium" : ""}>
                      <td className="py-2 px-2 font-mono">{row.model}</td>
                      <td className="py-2 px-2">{row.chronological_holdout.roc_auc}</td>
                      <td className="py-2 px-2">{row.chronological_holdout.pr_auc}</td>
                      <td className="py-2 px-2">{row.farmer_grouped_cv.roc_auc}</td>
                      <td className="py-2 px-2">{row.farmer_grouped_cv.pr_auc}</td>
                      <td className="py-2 px-2">{row.farmer_grouped_cv.brier_score}</td>
                      <td className="py-2 px-2">{row.farmer_grouped_cv.ece}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        );
      })}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="Causal ML Experiments Summary" badge={<ProvenanceBadge kind="causal" />}>
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 border-b text-slate-600">
              <tr>
                <th className="py-2 px-2">Experiment</th>
                <th className="py-2 px-2">Episodes</th>
                <th className="py-2 px-2">Linear DML ATE</th>
                <th className="py-2 px-2">R-Learner ATE</th>
                <th className="py-2 px-2">Support</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {Object.values(causal).map((e: any) => (
                <tr key={e.experiment_id}>
                  <td className="py-2 px-2 font-mono">{e.experiment_id}</td>
                  <td className="py-2 px-2">{e.n_episodes}</td>
                  <td className="py-2 px-2">{e.estimates.linear_dml.ate}</td>
                  <td className="py-2 px-2">{e.estimates.causal_forest_rlearner.ate}</td>
                  <td className="py-2 px-2">{(e.overlap_diagnostics.common_support_fraction_05_95 * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>

        <Card title="Farmer K-Means Silhouette Selection" subtitle={`Selected K=${data.farmer_clustering?.selected_k}`}>
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 border-b text-slate-600">
              <tr>
                <th className="py-2 px-2">K</th>
                <th className="py-2 px-2">Silhouette Score</th>
                <th className="py-2 px-2">Davies-Bouldin</th>
                <th className="py-2 px-2">Inertia</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {kMetrics.map((m: any) => (
                <tr key={m.k} className={m.k === data.farmer_clustering?.selected_k ? "bg-emerald-50 font-semibold" : ""}>
                  <td className="py-2 px-2">{m.k}</td>
                  <td className="py-2 px-2">{m.silhouette_score}</td>
                  <td className="py-2 px-2">{m.davies_bouldin_index}</td>
                  <td className="py-2 px-2">{m.inertia}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>
    </div>
  );
};
