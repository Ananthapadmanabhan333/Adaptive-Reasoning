import React from "react";
import { AlertTriangle, Inbox, Loader2 } from "lucide-react";

export function SectionHeader({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow: string;
  title: string;
  description?: string;
  actions?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-3 border-b border-lab-border pb-5 md:flex-row md:items-end md:justify-between">
      <div className="space-y-1.5">
        <div className="font-mono text-[11px] font-medium uppercase tracking-[0.14em] text-lab-blue">
          {eyebrow}
        </div>
        <h1 className="text-2xl font-semibold tracking-tight text-lab-text">{title}</h1>
        {description && <p className="max-w-3xl text-sm leading-relaxed text-lab-muted">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function LabCard({
  title,
  subtitle,
  rightSlot,
  children,
  className = "",
}: {
  title?: string;
  subtitle?: string;
  rightSlot?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section
      className={`rounded-lg border border-lab-border bg-lab-surface p-5 ${className}`}
    >
      {(title || rightSlot) && (
        <div className="mb-4 flex items-start justify-between gap-3">
          <div>
            {title && <h2 className="text-sm font-semibold tracking-tight text-lab-text">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-xs text-lab-muted">{subtitle}</p>}
          </div>
          {rightSlot}
        </div>
      )}
      {children}
    </section>
  );
}

export function MetricTile({
  label,
  value,
  sublabel,
  tone = "default",
}: {
  label: string;
  value: string;
  sublabel?: string;
  tone?: "default" | "blue" | "violet" | "emerald" | "amber" | "rose";
}) {
  const toneClass: Record<string, string> = {
    default: "text-lab-text",
    blue: "text-lab-blue",
    violet: "text-lab-violet",
    emerald: "text-lab-emerald",
    amber: "text-lab-amber",
    rose: "text-lab-rose",
  };
  return (
    <div className="rounded-lg border border-lab-border bg-lab-surface px-4 py-3.5">
      <div className="font-mono text-[11px] uppercase tracking-wider text-lab-muted">{label}</div>
      <div className={`mt-1.5 font-mono text-2xl font-semibold tabular-nums ${toneClass[tone]}`}>
        {value}
      </div>
      {sublabel && <div className="mt-1 text-xs text-lab-subtle">{sublabel}</div>}
    </div>
  );
}

export function StatusBadge({
  label,
  tone = "neutral",
}: {
  label: string;
  tone?: "neutral" | "blue" | "violet" | "emerald" | "amber" | "rose";
}) {
  const styles: Record<string, string> = {
    neutral: "border-lab-border bg-lab-elevated text-lab-muted",
    blue: "border-lab-blue/30 bg-lab-blue/10 text-lab-blue",
    violet: "border-lab-violet/30 bg-lab-violet/10 text-lab-violet",
    emerald: "border-lab-emerald/30 bg-lab-emerald/10 text-lab-emerald",
    amber: "border-lab-amber/30 bg-lab-amber/10 text-lab-amber",
    rose: "border-lab-rose/30 bg-lab-rose/10 text-lab-rose",
  };
  return (
    <span
      className={`inline-flex items-center rounded border px-2 py-0.5 font-mono text-[11px] font-medium ${styles[tone]}`}
    >
      {label}
    </span>
  );
}

export function LoadingState({ message = "Loading laboratory telemetry..." }: { message?: string }) {
  return (
    <div className="flex items-center justify-center gap-2.5 rounded-lg border border-lab-border bg-lab-surface px-6 py-12 text-sm text-lab-muted">
      <Loader2 className="h-4 w-4 animate-spin text-lab-blue" />
      <span>{message}</span>
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="flex flex-col items-start justify-between gap-3 rounded-lg border border-lab-rose/35 bg-lab-rose/5 p-5 sm:flex-row sm:items-center">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-lab-rose" />
        <div>
          <div className="text-sm font-medium text-lab-text">Backend Telemetry Error</div>
          <div className="mt-0.5 font-mono text-xs text-lab-muted">{message}</div>
        </div>
      </div>
      {onRetry && (
        <button
          onClick={onRetry}
          className="rounded border border-lab-border bg-lab-elevated px-3 py-1.5 text-xs font-medium text-lab-text transition hover:border-lab-blue/60"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-lab-border bg-lab-surface/60 px-6 py-12 text-center">
      <Inbox className="h-6 w-6 text-lab-subtle" />
      <h3 className="mt-3 text-sm font-medium text-lab-text">{title}</h3>
      <p className="mt-1 max-w-md text-xs leading-relaxed text-lab-muted">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function formatPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(digits)}%`;
}

export function formatFlops(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  if (val >= 1e9) return `${(val / 1e9).toFixed(2)} GFLOPs`;
  if (val >= 1e6) return `${(val / 1e6).toFixed(1)} MFLOPs`;
  if (val >= 1e3) return `${(val / 1e3).toFixed(1)} KFLOPs`;
  return `${val.toFixed(0)} FLOPs`;
}
