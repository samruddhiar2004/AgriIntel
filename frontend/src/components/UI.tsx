import React from "react";
import { AlertCircle, CheckCircle2, Info, Loader2 } from "lucide-react";

export const Card: React.FC<{
  title?: string;
  subtitle?: string;
  badge?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}> = ({ title, subtitle, badge, children, className = "" }) => (
  <div className={`bg-white rounded-xl border border-slate-200 shadow-sm p-5 ${className}`}>
    {(title || badge) && (
      <div className="flex items-start justify-between gap-3 mb-3">
        <div>
          {title && <h3 className="text-sm font-semibold text-slate-800">{title}</h3>}
          {subtitle && <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>}
        </div>
        {badge}
      </div>
    )}
    {children}
  </div>
);

export const KpiCard: React.FC<{
  label: string;
  value: string | number;
  sublabel?: string;
  tone?: "emerald" | "amber" | "rose" | "blue" | "slate";
}> = ({ label, value, sublabel, tone = "slate" }) => {
  const toneBorder: Record<string, string> = {
    emerald: "border-l-emerald-600",
    amber: "border-l-amber-500",
    rose: "border-l-rose-600",
    blue: "border-l-blue-600",
    slate: "border-l-slate-400",
  };
  return (
    <div className={`bg-white rounded-xl border border-slate-200 border-l-4 ${toneBorder[tone]} p-4 shadow-sm`}>
      <p className="text-xs font-medium uppercase tracking-wider text-slate-500">{label}</p>
      <p className="text-2xl font-bold text-slate-900 mt-1">{value}</p>
      {sublabel && <p className="text-xs text-slate-500 mt-1">{sublabel}</p>}
    </div>
  );
};

export const ProvenanceBadge: React.FC<{
  kind: "observed" | "predictive" | "causal" | "rule" | "exploratory";
  label?: string;
}> = ({ kind, label }) => {
  const styles: Record<string, string> = {
    observed: "bg-emerald-50 text-emerald-800 border-emerald-200",
    predictive: "bg-blue-50 text-blue-800 border-blue-200",
    causal: "bg-purple-50 text-purple-800 border-purple-200",
    rule: "bg-amber-50 text-amber-800 border-amber-200",
    exploratory: "bg-rose-50 text-rose-800 border-rose-200",
  };
  const defaults: Record<string, string> = {
    observed: "Observed Telemetry",
    predictive: "ML Prediction",
    causal: "Causal Estimate",
    rule: "Expert Rule",
    exploratory: "Exploratory",
  };
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium border ${styles[kind]}`}>
      {label || defaults[kind]}
    </span>
  );
};

export const PriorityBadge: React.FC<{ priority: string }> = ({ priority }) => {
  const cls =
    priority === "HIGH"
      ? "bg-rose-100 text-rose-800 border-rose-200"
      : priority === "MEDIUM" || priority === "MODERATE"
      ? "bg-amber-100 text-amber-800 border-amber-200"
      : "bg-emerald-100 text-emerald-800 border-emerald-200";
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-semibold border ${cls}`}>
      {priority}
    </span>
  );
};

export const LoadingState: React.FC<{ message?: string }> = ({ message = "Loading analytical data..." }) => (
  <div className="flex items-center justify-center py-16 text-slate-500 gap-2.5">
    <Loader2 className="w-5 h-5 animate-spin text-emerald-700" />
    <span className="text-sm font-medium">{message}</span>
  </div>
);

export const ErrorState: React.FC<{ message: string }> = ({ message }) => (
  <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 flex items-start gap-3 text-rose-800">
    <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
    <div>
      <p className="text-sm font-semibold">Unable to load data</p>
      <p className="text-xs mt-0.5">{message}</p>
    </div>
  </div>
);

export const InfoBanner: React.FC<{ title: string; message: string }> = ({ title, message }) => (
  <div className="rounded-xl border border-blue-200 bg-blue-50/70 p-3.5 flex items-start gap-3 text-blue-900">
    <Info className="w-4 h-4 shrink-0 mt-0.5 text-blue-700" />
    <div className="text-xs leading-relaxed">
      <span className="font-semibold">{title}: </span>
      <span>{message}</span>
    </div>
  </div>
);

export const SuccessToast: React.FC<{ message: string }> = ({ message }) => (
  <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 flex items-center gap-2 text-xs text-emerald-800 font-medium">
    <CheckCircle2 className="w-4 h-4 text-emerald-700" />
    <span>{message}</span>
  </div>
);
