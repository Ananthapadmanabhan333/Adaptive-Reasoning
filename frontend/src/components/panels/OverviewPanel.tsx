import React from "react";
import { ArrowRight, CheckCircle2, Cpu, Database, FlaskConical, ShieldCheck } from "lucide-react";
import type { DatasetInfo, HealthResponse, OverviewResponse } from "../../types/api";
import {
  ErrorState,
  LabCard,
  LoadingState,
  MetricTile,
  SectionHeader,
  StatusBadge,
  formatPct,
} from "../ui/Primitives";

export function OverviewPanel({
  overview,
  health,
  datasets,
  loading,
  error,
  onRetry,
  onNavigate,
}: {
  overview: OverviewResponse | null;
  health: HealthResponse | null;
  datasets: DatasetInfo[];
  loading: boolean;
  error: string | null;
  onRetry: () => void;
  onNavigate: (tab: string) => void;
}) {
  if (loading) return <LoadingState message="Loading research overview and verified laboratory telemetry..." />;
  if (error) return <ErrorState message={error} onRetry={onRetry} />;
  if (!overview) return null;

  const km = overview.key_verified_metrics;
  const verdictTone = (v: string): "emerald" | "blue" | "amber" | "violet" => {
    const low = v.toLowerCase();
    if (low.startsWith("supported")) return "emerald";
    if (low.includes("partially")) return "blue";
    if (low.includes("conditionally")) return "violet";
    return "amber";
  };

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="ADAPTIVE-REASON · Research Foundation & Laboratory Status"
        title="Continual Learning & Adaptive Intelligence Under Distribution Shift"
        description="An independent, reproducible research workbench investigating Budgeted Non-Stationary Continual Learning (B-NSCL) without oracle task boundaries."
        actions={
          <>
            <button
              onClick={() => onNavigate("lab")}
              className="inline-flex items-center gap-1.5 rounded-md bg-lab-blue px-3.5 py-2 text-xs font-medium text-white transition hover:bg-lab-blue/90"
            >
              <FlaskConical className="h-3.5 w-3.5" />
              Launch Experiment
            </button>
            <button
              onClick={() => onNavigate("benchmarks")}
              className="inline-flex items-center gap-1.5 rounded-md border border-lab-border bg-lab-elevated px-3.5 py-2 text-xs font-medium text-lab-text transition hover:border-lab-blue/50"
            >
              View Multi-Seed Results
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </>
        }
      />

      {/* Central Research Question */}
      <LabCard className="border-l-2 border-l-lab-blue">
        <div className="font-mono text-[11px] uppercase tracking-[0.14em] text-lab-blue">
          Central Research Question
        </div>
        <blockquote className="mt-2 text-base font-medium leading-relaxed text-lab-text">
          “{overview.central_research_question}”
        </blockquote>
        <div className="mt-4 grid gap-2.5 sm:grid-cols-2">
          {overview.objectives.map((obj, idx) => (
            <div key={idx} className="flex items-start gap-2 text-xs leading-relaxed text-lab-muted">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-lab-violet" />
              <span>{obj}</span>
            </div>
          ))}
        </div>
      </LabCard>

      {/* Key Verified Empirical Metrics */}
      <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        <MetricTile
          label="Archived Raw Runs"
          value={String(overview.experiment_status.archived_raw_runs)}
          sublabel="4 completed multi-seed suites (no runs omitted)"
          tone="blue"
        />
        <MetricTile
          label="Stationary FLOP Savings"
          value={
            km.stationary_flop_reduction_vs_der_pct !== null
              ? `-${km.stationary_flop_reduction_vs_der_pct}%`
              : "—"
          }
          sublabel="ADAPTIVE-REASON (DT) vs. DER++ at equal accuracy"
          tone="emerald"
        />
        <MetricTile
          label="Tight Budget (120M FLOPs)"
          value={formatPct(km.tight_budget_120m_adaptive_anytime_acc)}
          sublabel={`vs. ${formatPct(km.tight_budget_120m_der_anytime_acc)} fixed DER++ (+27.1 pp)`}
          tone="violet"
        />
        <MetricTile
          label="Permuted MNIST Retention"
          value={formatPct(km.permuted_mnist_adaptive_retention)}
          sublabel="5-seed mean at 28.6% lower FLOPs vs. DER++"
          tone="default"
        />
      </div>

      {/* Research Architecture Pipeline */}
      <LabCard
        title="Causal Continual Learning Architecture"
        subtitle="Prequential test-then-train loop with strict TaskLeakageError firewall and charged controller FLOPs"
      >
        <div className="grid gap-3 md:grid-cols-5">
          {overview.architecture_stages.map((st, idx) => (
            <div
              key={st.stage}
              className="flex flex-col justify-between rounded-md border border-lab-border bg-lab-elevated/60 p-3.5"
            >
              <div>
                <div className="font-mono text-[11px] font-semibold text-lab-blue">{st.stage}</div>
                <p className="mt-1.5 text-xs leading-relaxed text-lab-muted">{st.detail}</p>
              </div>
              <div className="mt-3 font-mono text-[10px] text-lab-subtle">STAGE 0{idx + 1}</div>
            </div>
          ))}
        </div>
      </LabCard>

      {/* Honest Hypothesis Verdicts */}
      <LabCard
        title="Empirical Hypothesis Assessment (H1–H4)"
        subtitle="Verified via 5-seed paired t-tests, Wilcoxon signed-rank tests, and Holm-Bonferroni correction"
      >
        <div className="grid gap-3 md:grid-cols-2">
          {overview.hypothesis_verdicts.map((h) => (
            <div
              key={h.id}
              className="rounded-md border border-lab-border bg-lab-elevated/40 p-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-xs font-semibold text-lab-text">
                  {h.id} · {h.title}
                </span>
                <StatusBadge label={h.verdict} tone={verdictTone(h.verdict)} />
              </div>
              <p className="mt-2 text-xs leading-relaxed text-lab-muted">{h.summary}</p>
            </div>
          ))}
        </div>
      </LabCard>

      {/* Hardware / Model Status & Dataset Catalog */}
      <div className="grid gap-4 lg:grid-cols-3">
        <LabCard
          title="Runtime & Execution Environment"
          subtitle="Live backend system telemetry"
          rightSlot={<StatusBadge label={health?.status === "ok" ? "API Online" : "Offline"} tone="emerald" />}
        >
          <dl className="space-y-2.5 text-xs">
            <div className="flex items-center justify-between border-b border-lab-borderSoft pb-2">
              <dt className="flex items-center gap-1.5 text-lab-muted">
                <Cpu className="h-3.5 w-3.5 text-lab-blue" /> Compute Device
              </dt>
              <dd className="font-mono text-lab-text">{health?.device ?? "—"}</dd>
            </div>
            <div className="flex items-center justify-between border-b border-lab-borderSoft pb-2">
              <dt className="text-lab-muted">PyTorch / Threads</dt>
              <dd className="font-mono text-lab-text">
                {health?.torch_version ?? "—"} ({health?.cpu_count ?? "—"} CPUs)
              </dd>
            </div>
            <div className="flex items-center justify-between border-b border-lab-borderSoft pb-2">
              <dt className="text-lab-muted">Interactive Jobs</dt>
              <dd className="font-mono text-lab-text">
                {health?.active_jobs ?? 0} active · {health?.completed_jobs ?? 0} completed
              </dd>
            </div>
            <div className="flex items-center justify-between">
              <dt className="flex items-center gap-1.5 text-lab-muted">
                <ShieldCheck className="h-3.5 w-3.5 text-lab-emerald" /> Security Mode
              </dt>
              <dd className="font-mono text-lab-emerald">Pydantic Allowlist</dd>
            </div>
          </dl>
        </LabCard>

        <LabCard
          title="Benchmark & Dataset Inventory"
          subtitle="Verified licenses, staging status, and scope boundaries"
          className="lg:col-span-2"
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-lab-border font-mono text-[10px] uppercase tracking-wider text-lab-muted">
                  <th className="pb-2 pr-3">Dataset</th>
                  <th className="pb-2 pr-3">Modality</th>
                  <th className="pb-2 pr-3">License</th>
                  <th className="pb-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-lab-borderSoft">
                {datasets.map((d) => (
                  <tr key={d.id} className="hover:bg-lab-elevated/40">
                    <td className="py-2 pr-3 font-medium text-lab-text">
                      <div className="flex items-center gap-1.5">
                        <Database className="h-3 w-3 text-lab-subtle" />
                        {d.name}
                      </div>
                    </td>
                    <td className="py-2 pr-3 text-lab-muted">{d.modality}</td>
                    <td className="py-2 pr-3 font-mono text-[11px] text-lab-muted">{d.license}</td>
                    <td className="py-2">
                      <StatusBadge
                        label={d.staged ? "Staged" : "Planned (GPU)"}
                        tone={d.staged ? "emerald" : "amber"}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </LabCard>
      </div>
    </div>
  );
}
