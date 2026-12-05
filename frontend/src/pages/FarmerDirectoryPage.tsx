import React, { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { apiFetch } from "../api/client";
import { Card, ErrorState, InfoBanner, LoadingState, PriorityBadge } from "../components/UI";
import { useApp } from "../context/AppContext";

export const FarmerDirectoryPage: React.FC = () => {
  const { filters, selectFarmer } = useApp();
  const navigate = useNavigate();
  const [search, setSearch] = useState("");
  const [soilFilter, setSoilFilter] = useState<string>("");
  const [page, setPage] = useState(1);
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    const params = new URLSearchParams({ page: String(page), page_size: "25" });
    if (filters.district) params.set("district", filters.district);
    if (filters.taluka) params.set("taluka", filters.taluka);
    if (search.trim()) params.set("q", search.trim());
    if (soilFilter) params.set("soil_lab_available", soilFilter);

    apiFetch(`/api/v1/farmers?${params.toString()}`)
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, [filters.district, filters.taluka, search, soilFilter, page]);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Farmer Directory</h1>
          <p className="text-xs text-slate-500 mt-0.5">
            Anonymized multi-farmer registry (PII-protected: Farmer_Name, Mobile_Number, and exact coordinates are masked/excluded).
          </p>
        </div>
        <div className="flex flex-wrap gap-2 text-xs">
          <input
            type="text"
            value={search}
            onChange={(e) => { setSearch(e.target.value); setPage(1); }}
            placeholder="Search Farmer_ID, Taluka, Factory..."
            className="border border-slate-300 rounded-lg px-3 py-1.5 bg-white w-64"
          />
          <select
            value={soilFilter}
            onChange={(e) => { setSoilFilter(e.target.value); setPage(1); }}
            className="border border-slate-300 rounded-lg px-2.5 py-1.5 bg-white"
          >
            <option value="">All Soil Lab Status</option>
            <option value="true">Soil Lab Available (151)</option>
            <option value="false">Soil Lab Missing (53)</option>
          </select>
        </div>
      </div>

      <InfoBanner
        title="Entity Accounting"
        message={
          data
            ? `Showing ${data.items.length} of ${data.total_farmers} farmers (${data.total_plots_in_filter} farm plots · ${data.total_observations_in_filter.toLocaleString()} daily observations).`
            : "Loading directory..."
        }
      />

      {loading ? (
        <LoadingState />
      ) : error ? (
        <ErrorState message={error} />
      ) : (
        <Card>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 border-b text-slate-600">
                <tr>
                  <th className="py-2.5 px-2">Farmer ID</th>
                  <th className="py-2.5 px-2">District / Taluka</th>
                  <th className="py-2.5 px-2">Plots</th>
                  <th className="py-2.5 px-2">Area (ac)</th>
                  <th className="py-2.5 px-2">Obs / Sat</th>
                  <th className="py-2.5 px-2">Mean NDVI</th>
                  <th className="py-2.5 px-2">Soil Lab</th>
                  <th className="py-2.5 px-2">Priority</th>
                  <th className="py-2.5 px-2">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.items.map((f: any) => (
                  <tr key={f.farmer_id} className="hover:bg-slate-50">
                    <td className="py-2 px-2 font-mono text-slate-800">
                      {f.farmer_id}
                      {f.is_blank_farmer_id && (
                        <span className="ml-1.5 text-[10px] px-1.5 py-0.5 rounded bg-amber-100 text-amber-800">Quarantined ID</span>
                      )}
                    </td>
                    <td className="py-2 px-2">{f.district} / {f.taluka}</td>
                    <td className="py-2 px-2">{f.plot_count}</td>
                    <td className="py-2 px-2">{f.total_farm_area_acre ?? "—"}</td>
                    <td className="py-2 px-2">{f.observation_count} / {f.satellite_obs_count}</td>
                    <td className="py-2 px-2 font-mono">{f.mean_observed_ndvi ?? "—"}</td>
                    <td className="py-2 px-2">{f.soil_lab_available ? "Yes" : "Missing"}</td>
                    <td className="py-2 px-2"><PriorityBadge priority={f.overall_priority} /></td>
                    <td className="py-2 px-2">
                      <button
                        onClick={() => { selectFarmer(f.farmer_id); navigate("/farmer-intel"); }}
                        className="px-2.5 py-1 rounded bg-emerald-50 hover:bg-emerald-100 text-emerald-800 font-medium"
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="flex items-center justify-between mt-4 text-xs text-slate-600">
            <span>Page {data.page} · Total {data.total_farmers} farmers</span>
            <div className="flex gap-2">
              <button
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="px-3 py-1 rounded border disabled:opacity-40"
              >
                Previous
              </button>
              <button
                disabled={page * data.page_size >= data.total_farmers}
                onClick={() => setPage((p) => p + 1)}
                className="px-3 py-1 rounded border disabled:opacity-40"
              >
                Next
              </button>
            </div>
          </div>
        </Card>
      )}
    </div>
  );
};
