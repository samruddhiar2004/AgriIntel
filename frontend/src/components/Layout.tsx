import React, { useState } from "react";
import { NavLink } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Brain,
  ClipboardCheck,
  FileSpreadsheet,
  GitBranch,
  LayoutDashboard,
  Menu,
  Settings,
  Sprout,
  Users,
  X,
} from "lucide-react";
import { useApp } from "../context/AppContext";

const NAV_ITEMS = [
  { to: "/", label: "Main Dashboard", icon: LayoutDashboard },
  { to: "/predictive", label: "Predictive Intelligence", icon: Brain },
  { to: "/causal", label: "Causal Intelligence", icon: GitBranch },
  { to: "/farmer-intel", label: "Farmer Intelligence", icon: Users },
  { to: "/crop-intel", label: "Crop Intelligence", icon: Sprout },
  { to: "/recommendations", label: "Recommendations", icon: ClipboardCheck },
  { to: "/directory", label: "Farmer Directory", icon: Activity },
  { to: "/reports", label: "Reports & Analytics", icon: FileSpreadsheet },
  { to: "/model-performance", label: "Model Performance", icon: BarChart3 },
  { to: "/admin", label: "Administration", icon: Settings },
];

export const Layout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { filters, setFilters, filterOptions, farmerIds, auth, logout } = useApp();
  const [mobileOpen, setMobileOpen] = useState(false);

  const sidebarContent = (
    <div className="flex flex-col h-full bg-slate-900 text-slate-100 w-64">
      <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between">
        <div>
          <div className="flex items-center gap-2">
            <Sprout className="w-5 h-5 text-emerald-400" />
            <span className="font-bold text-base tracking-tight">AgriIntel</span>
          </div>
          <p className="text-[11px] text-slate-400 mt-0.5">Sugarcane Co 86032 · Predictive &amp; Causal</p>
        </div>
        <button className="lg:hidden text-slate-400" onClick={() => setMobileOpen(false)}>
          <X className="w-5 h-5" />
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-1">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              onClick={() => setMobileOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-emerald-600/20 text-emerald-300 border border-emerald-500/30"
                    : "text-slate-300 hover:bg-slate-800 hover:text-white"
                }`
              }
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span>{item.label}</span>
            </NavLink>
          );
        })}
      </nav>

      <div className="p-4 border-t border-slate-800 text-xs text-slate-400">
        {auth ? (
          <div className="flex items-center justify-between">
            <div>
              <p className="text-slate-200 font-medium">{auth.username}</p>
              <p className="text-[11px] uppercase text-emerald-400">{auth.role}</p>
            </div>
            <button
              onClick={logout}
              className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
            >
              Sign out
            </button>
          </div>
        ) : (
          <NavLink to="/admin" className="text-emerald-400 hover:underline font-medium">
            Sign in for Agronomist / Admin actions →
          </NavLink>
        )}
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-slate-50">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:block shrink-0">{sidebarContent}</aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/50" onClick={() => setMobileOpen(false)} />
          <div className="relative z-10">{sidebarContent}</div>
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Global Analytical Filter Header */}
        <header className="bg-white border-b border-slate-200 px-4 lg:px-6 py-3 sticky top-0 z-20">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <button
                className="lg:hidden p-1.5 rounded-lg border border-slate-200 text-slate-700"
                onClick={() => setMobileOpen(true)}
              >
                <Menu className="w-5 h-5" />
              </button>
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Analytical Scope:
              </span>
              <span
                className={`px-2.5 py-0.5 rounded-full text-xs font-semibold ${
                  filters.selectedFarmerId
                    ? "bg-blue-100 text-blue-800"
                    : "bg-emerald-100 text-emerald-800"
                }`}
              >
                {filters.selectedFarmerId
                  ? `Level 1 · Farmer ${filters.selectedFarmerId.slice(0, 14)}…`
                  : "Level 2 · All-Farmer Population (N=204)"}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                value={filters.district}
                onChange={(e) => setFilters((p) => ({ ...p, district: e.target.value, taluka: "" }))}
                className="border border-slate-300 rounded-lg px-2.5 py-1.5 bg-white text-slate-700"
              >
                <option value="">All Districts (14)</option>
                {filterOptions?.districts.map((d) => (
                  <option key={d} value={d}>{d}</option>
                ))}
              </select>

              <select
                value={filters.taluka}
                onChange={(e) => setFilters((p) => ({ ...p, taluka: e.target.value }))}
                className="border border-slate-300 rounded-lg px-2.5 py-1.5 bg-white text-slate-700"
              >
                <option value="">All Talukas (20)</option>
                {filterOptions?.talukas.map((t) => (
                  <option key={t} value={t}>{t}</option>
                ))}
              </select>

              <select
                value={filters.selectedFarmerId}
                onChange={(e) => setFilters((p) => ({ ...p, selectedFarmerId: e.target.value }))}
                className="border border-slate-300 rounded-lg px-2.5 py-1.5 bg-white text-slate-700 max-w-[220px]"
              >
                <option value="">All Farmers (Select for Level 1)</option>
                {farmerIds.map((fid) => (
                  <option key={fid} value={fid}>{fid}</option>
                ))}
              </select>

              {(filters.district || filters.taluka || filters.selectedFarmerId) && (
                <button
                  onClick={() => setFilters({ district: "", taluka: "", selectedFarmerId: "" })}
                  className="px-2.5 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 font-medium"
                >
                  Reset
                </button>
              )}
            </div>
          </div>
        </header>

        <main className="flex-1 p-4 lg:p-6 max-w-7xl w-full mx-auto">{children}</main>
      </div>
    </div>
  );
};
