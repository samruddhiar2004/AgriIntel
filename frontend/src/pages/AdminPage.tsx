import React, { useEffect, useState } from "react";
import { apiFetch } from "../api/client";
import { Card, KpiCard, SuccessToast } from "../components/UI";
import { useApp } from "../context/AppContext";

export const AdminPage: React.FC = () => {
  const { auth, login, logout } = useApp();
  const [username, setUsername] = useState("agronomist");
  const [password, setPassword] = useState("AgriAgro#2026");
  const [authErr, setAuthErr] = useState<string | null>(null);
  const [authMsg, setAuthMsg] = useState<string | null>(null);
  const [sysStatus, setSysStatus] = useState<any>(null);
  const [users, setUsers] = useState<any[]>([]);

  useEffect(() => {
    if (auth?.role === "admin") {
      Promise.all([
        apiFetch("/api/v1/admin/system-status", { token: auth.access_token }),
        apiFetch("/api/v1/auth/users", { token: auth.access_token }),
      ])
        .then(([sys, u]) => {
          setSysStatus(sys);
          setUsers(u as any[]);
        })
        .catch(() => {});
    } else {
      setSysStatus(null);
      setUsers([]);
    }
  }, [auth]);

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthErr(null);
    setAuthMsg(null);
    try {
      await login(username, password);
      setAuthMsg(`Signed in as ${username}`);
    } catch (err: any) {
      setAuthErr(err.message);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Administration &amp; Governance</h1>
        <p className="text-xs text-slate-500 mt-0.5">
          Role-based JWT authentication (admin, agronomist, analyst), system health, PII governance status, and audit trail.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="Authentication Session" subtitle="Demo credentials for local validation: admin / agronomist / analyst">
          {auth ? (
            <div className="space-y-3 text-xs">
              <p>Signed in as <strong>{auth.full_name}</strong> (<code>{auth.username}</code> · Role: <strong className="uppercase text-emerald-700">{auth.role}</strong>)</p>
              <button onClick={logout} className="px-3 py-1.5 rounded-lg bg-slate-800 text-white font-medium">
                Sign Out
              </button>
            </div>
          ) : (
            <form onSubmit={handleLogin} className="space-y-3 text-xs">
              <div>
                <label className="block text-slate-600 mb-1">Username</label>
                <input value={username} onChange={(e) => setUsername(e.target.value)} className="w-full border rounded-lg px-3 py-1.5" />
              </div>
              <div>
                <label className="block text-slate-600 mb-1">Password</label>
                <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} className="w-full border rounded-lg px-3 py-1.5" />
              </div>
              <div className="flex flex-wrap gap-2">
                <button type="submit" className="px-4 py-2 rounded-lg bg-emerald-700 text-white font-semibold hover:bg-emerald-800">
                  Sign In
                </button>
                <button type="button" onClick={() => { setUsername("admin"); setPassword("AgriAdmin#2026"); }} className="px-2.5 py-1.5 rounded border text-slate-700">
                  Use Admin
                </button>
                <button type="button" onClick={() => { setUsername("agronomist"); setPassword("AgriAgro#2026"); }} className="px-2.5 py-1.5 rounded border text-slate-700">
                  Use Agronomist
                </button>
              </div>
              {authErr && <p className="text-rose-700 font-medium">{authErr}</p>}
              {authMsg && <SuccessToast message={authMsg} />}
            </form>
          )}
        </Card>

        <Card title="Data Governance &amp; Security Controls" subtitle="Active architectural guarantees">
          <ul className="text-xs space-y-2 text-slate-700 list-disc pl-4">
            <li><strong>Raw Dataset Immutability:</strong> <code>data/raw/HUB_FARMERS_DAILY_DATA.csv</code> is read-only and never modified.</li>
            <li><strong>PII Isolation:</strong> <code>Farmer_Name</code>, <code>Mobile_Number</code>, and raw <code>Latitude/Longitude</code> are stripped from curated analytics and ML matrices.</li>
            <li><strong>Zero Fabrication:</strong> Missing satellite passes, empty yield columns, and 53 soil-missing farmers are never fabricated.</li>
            <li><strong>HPC &amp; Azure Ready:</strong> Standalone <code>ml/</code> package decoupled from FastAPI &amp; PostgreSQL ORM.</li>
          </ul>
        </Card>
      </div>

      {sysStatus && (
        <>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <KpiCard label="DB Backend" value={sysStatus.operational_db_backend} sublabel={`API v${sysStatus.api_version}`} tone="emerald" />
            <KpiCard label="Curated Rows" value={sysStatus.curated_rows_loaded.toLocaleString()} sublabel={`${sysStatus.farmers_loaded} farmers · ${sysStatus.plots_loaded} plots`} tone="blue" />
            <KpiCard label="PII Guard" value={sysStatus.pii_protection_active ? "ACTIVE" : "OFF"} sublabel="Zero PII in APIs" tone="emerald" />
            <KpiCard label="Registered Users" value={users.length} sublabel="RBAC enabled" tone="slate" />
          </div>

          <Card title="Recent System Audit Logs">
            <div className="overflow-x-auto max-h-64">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-50 border-b text-slate-600">
                  <tr>
                    <th className="py-2 px-2">Timestamp</th>
                    <th className="py-2 px-2">Actor</th>
                    <th className="py-2 px-2">Role</th>
                    <th className="py-2 px-2">Action</th>
                    <th className="py-2 px-2">Target</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {sysStatus.audit_logs.map((l: any) => (
                    <tr key={l.id}>
                      <td className="py-1.5 px-2 font-mono">{l.created_at?.slice(0, 19)}</td>
                      <td className="py-1.5 px-2">{l.actor_username}</td>
                      <td className="py-1.5 px-2 uppercase">{l.actor_role}</td>
                      <td className="py-1.5 px-2 font-medium">{l.action}</td>
                      <td className="py-1.5 px-2">{l.target_resource}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </div>
  );
};
