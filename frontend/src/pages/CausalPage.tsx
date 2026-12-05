import React, { useEffect, useState } from "react";
import { apiFetch } from "../api/client";
import { PlotlyChart } from "../components/PlotlyChart";
import { Card, ErrorState, InfoBanner, KpiCard, LoadingState, ProvenanceBadge } from "../components/UI";
import { useApp } from "../context/AppContext";

export const CausalPage: React.FC = () => {
  const { filters } = useApp();
  const [causalData, setCausalData] = useState<any>(null);
  const [selectedExp, setSelectedExp] = useState<string>("C1_irrigation_to_ndmi");
  const [whatIfStage, setWhatIfStage] = useState<string>("Germination");
  const [baselineSm, setBaselineSm] = useState<number>(45);
  const [baselineNdvi, setBaselineNdvi] = useState<number>(0.45);
  const [baselineNdmi, setBaselineNdmi] = useState<number>(0.12);
  const [whatIfResult, setWhatIfResult] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    apiFetch("/api/v1/causal/experiments")
      .then(setCausalData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  const runWhatIf = () => {
    apiFetch("/api/v1/causal/what-if", {
      method: "POST",
      body: JSON.stringify({
        farmer_id: filters.selectedFarmerId || null,
        experiment_id: selectedExp,
        growth_stage: whatIfStage,
        baseline_ndvi: baselineNdvi,
        baseline_ndmi: baselineNdmi,
        baseline_sm_min1: baselineSm,
      }),
    })
      .then(setWhatIfResult)
      .catch((e) => setError(e.message));
  };

  if (loading) return <LoadingState />;
  if (error) return <ErrorState message={error} />;
  if (!causalData) return null;

  const exp = causalData.experiments[selectedExp];
  const stageCates = exp?.heterogeneity_by_stage || [];
  const drivers = exp?.heterogeneity_drivers || [];
  const cfEst = exp?.estimates?.causal_forest_rlearner;
  const ldmlEst = exp?.estimates?.linear_dml;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Module 02 — Causal Intelligence</h1>
          <p className="text-xs text-slate-500 mt-0.5">
            Longitudinal satellite-pass-aligned causal identification, cross-fitted DML &amp; R-Learner CATE heterogeneity, and refutation checks.
          </p>
        </div>
        <select
          value={selectedExp}
          onChange={(e) => { setSelectedExp(e.target.value); setWhatIfResult(null); }}
          className="border border-slate-300 rounded-lg px-3 py-1.5 text-xs bg-white font-medium"
        >
          <option value="C1_irrigation_to_ndmi">C1: Irrigation (7d) → Subsequent ΔNDMI</option>
          <option value="C2_nitrogen_to_ndvi">C2: Nitrogen (14d) → Subsequent ΔNDVI</option>
          <option value="C3_irrigation_to_pest_exploratory">C3 [Exploratory]: Irrigation → Pest Alert</option>
        </select>
      </div>

      <InfoBanner
        title="Causal Scope & Non-Claims"
        message="No causal effects on yield are claimed because actual yield columns are 100% unpopulated. Population ATE 95% confidence intervals span zero across all 3 experiments; CATE estimates show heterogeneous responsiveness across crop stages and baseline moisture."
      />

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <KpiCard label="Episodes / Farmers" value={`${exp.n_episodes} / ${exp.n_farmers}`} sublabel={`${exp.n_plots} distinct plots`} tone="blue" />
        <KpiCard label="Linear DML ATE" value={ldmlEst.ate} sublabel={`95% CI [${ldmlEst.ci_95[0]}, ${ldmlEst.ci_95[1]}]`} tone="slate" />
        <KpiCard label="R-Learner Forest ATE" value={cfEst.ate} sublabel={`Trimmed ATE: ${cfEst.trimmed_common_support_ate ?? "N/A"}`} tone="emerald" />
        <KpiCard label="Common Support [0.05,0.95]" value={`${(exp.overlap_diagnostics.common_support_fraction_05_95 * 100).toFixed(1)}%`} sublabel={`Treated rate ${(exp.overlap_diagnostics.treated_rate * 100).toFixed(1)}%`} tone="amber" />
      </div>

      {/* Causal DAG & What-If Simulator */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card
          title="Causal DAG Structure & Identification"
          subtitle={`Backdoor paths blocked: ${exp.dag_verification.backdoor_paths_blocked ? "YES" : "NO"} (${exp.dag_verification.adjustment_set_size} confounders)`}
          badge={<ProvenanceBadge kind={exp.confidence_level === "EXPLORATORY" ? "exploratory" : "causal"} />}
        >
          <div className="space-y-3">
            <div className="grid grid-cols-1 gap-2">
              {exp.dag.nodes.map((n: any) => (
                <div
                  key={n.id}
                  className={`p-2.5 rounded-lg border text-xs flex items-center justify-between ${
                    n.role === "treatment"
                      ? "bg-amber-50 border-amber-200 text-amber-900"
                      : n.role === "outcome"
                      ? "bg-emerald-50 border-emerald-200 text-emerald-900"
                      : "bg-slate-50 border-slate-200 text-slate-800"
                  }`}
                >
                  <span className="font-medium">{n.label}</span>
                  <span className="uppercase text-[10px] font-bold tracking-wider px-2 py-0.5 rounded bg-white border">
                    {n.role}
                  </span>
                </div>
              ))}
            </div>
            <p className="text-[11px] text-slate-500">
              Edges: {exp.dag.edges.map((e: any) => `${e.source} → ${e.target}`).join(" · ")}
            </p>
          </div>
        </Card>

        <Card title="Interactive What-If CATE Simulator" subtitle="Estimate individualized treatment effect under specified field conditions" badge={<ProvenanceBadge kind="causal" />}>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <label className="text-slate-600 block mb-1">Crop Growth Stage</label>
              <select value={whatIfStage} onChange={(e) => setWhatIfStage(e.target.value)} className="w-full border rounded-lg px-2.5 py-1.5">
                <option value="Germination">Germination</option>
                <option value="Tillering">Tillering</option>
                <option value="Grand Growth">Grand Growth</option>
                <option value="Ripening & Maturity">Ripening &amp; Maturity</option>
              </select>
            </div>
            <div>
              <label className="text-slate-600 block mb-1">Baseline Soil Moisture (%)</label>
              <input type="number" value={baselineSm} onChange={(e) => setBaselineSm(Number(e.target.value))} min={0} max={100} className="w-full border rounded-lg px-2.5 py-1.5" />
            </div>
            <div>
              <label className="text-slate-600 block mb-1">Baseline NDVI</label>
              <input type="number" step="0.05" value={baselineNdvi} onChange={(e) => setBaselineNdvi(Number(e.target.value))} min={0} max={1} className="w-full border rounded-lg px-2.5 py-1.5" />
            </div>
            <div>
              <label className="text-slate-600 block mb-1">Baseline NDMI</label>
              <input type="number" step="0.05" value={baselineNdmi} onChange={(e) => setBaselineNdmi(Number(e.target.value))} min={-1} max={1} className="w-full border rounded-lg px-2.5 py-1.5" />
            </div>
          </div>
          <button onClick={runWhatIf} className="mt-3 px-4 py-2 rounded-lg bg-purple-700 hover:bg-purple-800 text-white text-xs font-semibold">
            Simulate CATE Effect
          </button>
          {whatIfResult && (
            <div className="mt-4 p-3 rounded-lg bg-purple-50 border border-purple-200 text-xs space-y-1">
              <p>Estimated Individualized CATE: <strong className="text-sm text-purple-900">{whatIfResult.estimated_cate}</strong></p>
              <p>Population ATE: <strong>{whatIfResult.population_ate}</strong> (95% CI [{whatIfResult.population_ci_95[0]}, {whatIfResult.population_ci_95[1]}])</p>
              <p className="text-[11px] text-purple-800">{whatIfResult.disclaimer}</p>
            </div>
          )}
        </Card>
      </div>

      {/* CATE Heterogeneity Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="CATE Heterogeneity by Growth Stage" subtitle="Mean & median estimated treatment effect per stage" badge={<ProvenanceBadge kind="causal" />}>
          <PlotlyChart
            data={[
              {
                x: stageCates.map((s: any) => s.stage),
                y: stageCates.map((s: any) => s.mean_cate),
                type: "bar",
                name: "Mean CATE",
                marker: { color: "#7e22ce" },
              },
              {
                x: stageCates.map((s: any) => s.stage),
                y: stageCates.map((s: any) => s.median_cate),
                type: "bar",
                name: "Median CATE",
                marker: { color: "#0284c7" },
              },
            ]}
            layout={{ barmode: "group", legend: { orientation: "h", y: 1.15 } }}
          />
        </Card>

        <Card title="Top Drivers of CATE Heterogeneity" subtitle="Effect modifier importances from R-Learner Causal Forest" badge={<ProvenanceBadge kind="causal" />}>
          <PlotlyChart
            data={[
              {
                x: drivers.map((d: any) => d.importance).reverse(),
                y: drivers.map((d: any) => d.feature).reverse(),
                type: "bar",
                orientation: "h",
                marker: { color: "#6d28d9" },
              },
            ]}
            layout={{ margin: { t: 20, r: 20, b: 40, l: 170 } }}
          />
        </Card>
      </div>

      {/* Refutations, Assumptions & Limitations */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="Refutation & Sensitivity Suite (25 Simulations)" subtitle="Placebo collapse & subset/common-cause stability">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 border-b text-slate-600">
              <tr>
                <th className="py-2 px-2">Refuter</th>
                <th className="py-2 px-2">Baseline Est</th>
                <th className="py-2 px-2">Refuted Est</th>
                <th className="py-2 px-2">p-value</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(exp.refutations || []).map((r: any) => (
                <tr key={r.refuter}>
                  <td className="py-2 px-2 font-medium">{r.refuter}</td>
                  <td className="py-2 px-2 font-mono">{r.estimated_effect}</td>
                  <td className="py-2 px-2 font-mono">{r.new_effect}</td>
                  <td className="py-2 px-2 font-mono">{r.p_value ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>

        <Card title="Documented Assumptions & Limitations" subtitle={`Backend: ${exp.backend}`}>
          <div className="space-y-3 text-xs">
            <div>
              <p className="font-semibold text-slate-800 mb-1">Identification Assumptions</p>
              <ul className="list-disc pl-4 space-y-1 text-slate-600">
                {exp.assumptions.map((a: string, i: number) => <li key={i}>{a}</li>)}
              </ul>
            </div>
            <div>
              <p className="font-semibold text-rose-800 mb-1">Data Quality &amp; Scope Limitations</p>
              <ul className="list-disc pl-4 space-y-1 text-slate-600">
                {exp.limitations.map((l: string, i: number) => <li key={i}>{l}</li>)}
              </ul>
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
};
