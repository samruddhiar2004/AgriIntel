import React, { useEffect, useState } from "react";
import { apiFetch } from "../api/client";
import { Card, ErrorState, InfoBanner, KpiCard, LoadingState, PriorityBadge, ProvenanceBadge, SuccessToast } from "../components/UI";
import { useApp } from "../context/AppContext";

export const RecommendationsPage: React.FC = () => {
  const { filters, selectFarmer, auth } = useApp();
  const [triage, setTriage] = useState<any>(null);
  const [rulesCatalog, setRulesCatalog] = useState<any>(null);
  const [farmerRec, setFarmerRec] = useState<any>(null);
  const [priorityFilter, setPriorityFilter] = useState<string>("");
  const [reviewStatus, setReviewStatus] = useState<string>("APPROVED");
  const [reviewNotes, setReviewNotes] = useState<string>("");
  const [modifiedAction, setModifiedAction] = useState<string>("");
  const [reviewMsg, setReviewMsg] = useState<string | null>(null);
  const [reviewErr, setReviewErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadTriage = () => {
    const params = new URLSearchParams({ limit: "80" });
    if (priorityFilter) params.set("priority", priorityFilter);
    if (filters.district) params.set("district", filters.district);
    return Promise.all([
      apiFetch(`/api/v1/recommendations/triage?${params.toString()}`),
      apiFetch("/api/v1/recommendations/rules"),
    ]);
  };

  useEffect(() => {
    setLoading(true);
    setError(null);
    loadTriage()
      .then(([tr, rules]) => {
        setTriage(tr);
        setRulesCatalog(rules);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, [priorityFilter, filters.district]);

  useEffect(() => {
    if (!filters.selectedFarmerId) {
      setFarmerRec(null);
      return;
    }
    apiFetch(`/api/v1/recommendations/farmers/${encodeURIComponent(filters.selectedFarmerId)}`)
      .then(setFarmerRec)
      .catch(() => setFarmerRec(null));
  }, [filters.selectedFarmerId]);

  const submitReview = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!farmerRec) return;
    setReviewMsg(null);
    setReviewErr(null);
    try {
      const updated = await apiFetch<any>(
        `/api/v1/recommendations/farmers/${encodeURIComponent(farmerRec.farmer_id)}/review`,
        {
          method: "POST",
          token: auth?.access_token,
          body: JSON.stringify({
            review_status: reviewStatus,
            agronomist_notes: reviewNotes || null,
            modified_action: reviewStatus === "MODIFIED" ? modifiedAction || null : null,
          }),
        }
      );
      setFarmerRec((prev: any) => ({ ...prev, agronomist_review: { ...prev.agronomist_review, ...updated } }));
      setReviewMsg(`Saved review (${updated.review_status}) by ${updated.reviewed_by}`);
      const [tr] = await loadTriage();
      setTriage(tr);
    } catch (err: any) {
      setReviewErr(err.message);
    }
  };

  if (loading) return <LoadingState />;
  if (error) return <ErrorState message={error} />;
  if (!triage) return null;

  const pop = triage.population_triage;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Module 05 — Recommendation Intelligence</h1>
          <p className="text-xs text-slate-500 mt-0.5">
            Evidence-backed decision support fusing observed conditions, predictive ML, causal CATE, peer context, and separated expert agronomic rules.
          </p>
        </div>
        <select
          value={priorityFilter}
          onChange={(e) => setPriorityFilter(e.target.value)}
          className="border border-slate-300 rounded-lg px-3 py-1.5 text-xs bg-white font-medium"
        >
          <option value="">All Priorities</option>
          <option value="HIGH">HIGH Priority</option>
          <option value="MEDIUM">MEDIUM Priority</option>
          <option value="LOW">LOW Priority</option>
        </select>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <KpiCard label="High Priority Farmers" value={pop.priority_counts.HIGH} sublabel="Acute stress or pest surveillance" tone="rose" />
        <KpiCard label="Medium Priority Farmers" value={pop.priority_counts.MEDIUM} sublabel="Canopy lag or soil lab gap" tone="amber" />
        <KpiCard label="Low / Routine Farmers" value={pop.priority_counts.LOW} sublabel="Routine monitoring" tone="emerald" />
        <KpiCard label="Pending Review Queue" value={triage.live_review_status_counts?.PENDING_REVIEW ?? pop.pending_agronomist_review_count} sublabel={`Ruleset ${pop.ruleset_version}`} tone="blue" />
      </div>

      <InfoBanner
        title="Prescription Safety Policy"
        message="Expert agronomic rules are strictly isolated from ML weights. AgriIntel never fabricates unsupported kg/ha fertilizer or liter/acre irrigation prescriptions; high-priority advisories require agronomist sign-off."
      />

      {/* Level 1 Evidence-Layered Advisory + Review Form */}
      {farmerRec && (
        <Card
          title={`Level 1 Advisory Bundle · Farmer ${farmerRec.farmer_id}`}
          subtitle={`${farmerRec.district} / ${farmerRec.taluka} · Segment: ${farmerRec.cluster_label} · Data Quality: ${farmerRec.data_quality.data_quality_tier} (${(farmerRec.data_quality.data_quality_score * 100).toFixed(0)}%)`}
          badge={<PriorityBadge priority={farmerRec.overall_priority} />}
          className="border-emerald-300"
        >
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="space-y-3 text-xs">
              <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
                <div className="flex items-center justify-between"><span className="font-semibold">1. Observed Conditions</span><ProvenanceBadge kind="observed" /></div>
                <p>NDVI: <strong>{farmerRec.evidence_layers.observed_summary.mean_observed_ndvi ?? "No Satellite"}</strong> ({farmerRec.evidence_layers.observed_summary.satellite_obs_count} passes) · Status: <strong>{farmerRec.evidence_layers.observed_summary.latest_crop_status}</strong></p>
                {farmerRec.data_quality.missingness_notes.length > 0 && (
                  <p className="text-amber-700">Gaps: {farmerRec.data_quality.missingness_notes.join("; ")}</p>
                )}
              </div>

              <div className="p-3 rounded-lg bg-blue-50/40 border border-blue-200 space-y-1">
                <div className="flex items-center justify-between"><span className="font-semibold">2. Predictive ML Summary</span><ProvenanceBadge kind="predictive" /></div>
                <p>7d Pest Alert Risk: <strong>{farmerRec.evidence_layers.predictive_ml_summary.pest_alert_risk_prob_7d !== null ? `${(farmerRec.evidence_layers.predictive_ml_summary.pest_alert_risk_prob_7d * 100).toFixed(1)}%` : "N/A"}</strong> · 7d Moisture/Heat Stress: <strong>{farmerRec.evidence_layers.predictive_ml_summary.weather_moisture_stress_prob_7d !== null ? `${(farmerRec.evidence_layers.predictive_ml_summary.weather_moisture_stress_prob_7d * 100).toFixed(1)}%` : "N/A"}</strong></p>
                <p className="text-[11px] text-slate-600">{farmerRec.evidence_layers.predictive_ml_summary.caveat}</p>
              </div>

              <div className="p-3 rounded-lg bg-purple-50/40 border border-purple-200 space-y-1">
                <div className="flex items-center justify-between"><span className="font-semibold">3. Causal Intervention Context</span><ProvenanceBadge kind="causal" /></div>
                <p>Est. Irrigation CATE (ΔNDMI): <strong>{farmerRec.evidence_layers.causal_ml_comparison.irrigation_intervention.farmer_estimated_cate_delta_ndmi ?? "N/A"}</strong> · Est. Nitrogen CATE (ΔNDVI): <strong>{farmerRec.evidence_layers.causal_ml_comparison.nitrogen_intervention.farmer_estimated_cate_delta_ndvi ?? "N/A"}</strong></p>
                <p className="text-[11px] text-slate-600">{farmerRec.evidence_layers.causal_ml_comparison.irrigation_intervention.interpretation}</p>
              </div>

              <div className="space-y-2">
                <div className="flex items-center justify-between"><span className="font-semibold">4. Triggered Agronomic Rules</span><ProvenanceBadge kind="rule" /></div>
                {farmerRec.recommendations.map((r: any) => (
                  <div key={r.rule_id} className="p-2.5 rounded-lg border border-amber-200 bg-amber-50/40">
                    <div className="flex items-center justify-between mb-1">
                      <span className="font-semibold text-slate-900">{r.title}</span>
                      <PriorityBadge priority={r.priority} />
                    </div>
                    <p className="text-slate-700">{r.recommended_action}</p>
                    <p className="text-[11px] text-slate-500 mt-1">Evidence: {r.trigger_evidence}</p>
                  </div>
                ))}
              </div>
            </div>

            {/* Agronomist Sign-off Workflow */}
            <div className="border border-slate-200 rounded-xl p-4 bg-slate-50 space-y-3 text-xs h-fit">
              <div className="flex items-center justify-between">
                <h4 className="font-semibold text-sm text-slate-900">Agronomist Review &amp; Sign-Off</h4>
                <span className="px-2 py-0.5 rounded bg-white border font-mono text-[11px]">
                  {farmerRec.agronomist_review.review_status}
                </span>
              </div>
              {farmerRec.agronomist_review.reviewed_by && (
                <p className="text-slate-600">
                  Last reviewed by <strong>{farmerRec.agronomist_review.reviewed_by}</strong> on {farmerRec.agronomist_review.reviewed_at?.slice(0, 10)}
                </p>
              )}
              {!auth || !["agronomist", "admin"].includes(auth.role) ? (
                <p className="text-amber-800 bg-amber-50 border border-amber-200 p-2.5 rounded-lg">
                  Sign in as <strong>agronomist</strong> or <strong>admin</strong> in Administration to submit or modify reviews.
                </p>
              ) : (
                <form onSubmit={submitReview} className="space-y-2.5">
                  <div>
                    <label className="block text-slate-600 mb-1">Decision</label>
                    <select value={reviewStatus} onChange={(e) => setReviewStatus(e.target.value)} className="w-full border rounded-lg px-2.5 py-1.5 bg-white">
                      <option value="APPROVED">APPROVED</option>
                      <option value="MODIFIED">MODIFIED</option>
                      <option value="REJECTED">REJECTED</option>
                      <option value="PENDING_REVIEW">PENDING_REVIEW</option>
                    </select>
                  </div>
                  {reviewStatus === "MODIFIED" && (
                    <div>
                      <label className="block text-slate-600 mb-1">Modified Field Action</label>
                      <textarea value={modifiedAction} onChange={(e) => setModifiedAction(e.target.value)} rows={2} className="w-full border rounded-lg px-2.5 py-1.5 bg-white" placeholder="Specify site-validated field action..." />
                    </div>
                  )}
                  <div>
                    <label className="block text-slate-600 mb-1">Agronomist Notes</label>
                    <textarea value={reviewNotes} onChange={(e) => setReviewNotes(e.target.value)} rows={3} className="w-full border rounded-lg px-2.5 py-1.5 bg-white" placeholder="Verification notes..." />
                  </div>
                  <button type="submit" className="px-4 py-2 rounded-lg bg-emerald-700 hover:bg-emerald-800 text-white font-semibold">
                    Persist Review Decision
                  </button>
                </form>
              )}
              {reviewMsg && <SuccessToast message={reviewMsg} />}
              {reviewErr && <p className="text-rose-700 font-medium">{reviewErr}</p>}
            </div>
          </div>
        </Card>
      )}

      {/* Triage Queue Table */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <Card title={`Population Triage Queue (${triage.total_matching} Farmers)`} subtitle="Click any farmer to inspect full evidence layers & sign off" className="lg:col-span-2">
          <div className="overflow-x-auto max-h-96">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 border-b text-slate-600">
                <tr>
                  <th className="py-2 px-2">Farmer ID</th>
                  <th className="py-2 px-2">District</th>
                  <th className="py-2 px-2">Priority</th>
                  <th className="py-2 px-2">Primary Advisory</th>
                  <th className="py-2 px-2">Data Quality</th>
                  <th className="py-2 px-2">Review Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {triage.items.map((item: any) => (
                  <tr
                    key={item.farmer_id}
                    onClick={() => selectFarmer(item.farmer_id)}
                    className={`cursor-pointer hover:bg-emerald-50 ${filters.selectedFarmerId === item.farmer_id ? "bg-emerald-50" : ""}`}
                  >
                    <td className="py-2 px-2 font-mono text-blue-700">{item.farmer_id.slice(0, 14)}…</td>
                    <td className="py-2 px-2">{item.district}</td>
                    <td className="py-2 px-2"><PriorityBadge priority={item.overall_priority} /></td>
                    <td className="py-2 px-2">{item.top_rule?.title ?? "—"}</td>
                    <td className="py-2 px-2">{item.data_quality.data_quality_tier}</td>
                    <td className="py-2 px-2 font-mono text-[11px]">{item.agronomist_review.review_status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card title="Separated Expert Agronomic Rules" subtitle={`Catalog ${pop.ruleset_version}`} badge={<ProvenanceBadge kind="rule" />}>
          <div className="space-y-2.5 max-h-96 overflow-y-auto text-xs">
            {Object.values(rulesCatalog || {}).map((r: any) => (
              <div key={r.rule_id} className="p-2.5 rounded-lg border border-slate-200 bg-slate-50">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-slate-800">{r.title}</span>
                  <PriorityBadge priority={r.priority} />
                </div>
                <p className="text-slate-600 mt-1">{r.trigger_description}</p>
                <p className="text-[11px] text-slate-500 mt-1">Triggered: <strong>{pop.rule_trigger_counts?.[r.rule_id] ?? 0}</strong> farmers</p>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
};
