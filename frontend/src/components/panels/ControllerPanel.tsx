import React, { useEffect, useState } from "react";
import { BrainCircuit } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../../api/client";
import type { AdaptationDecisionItem, AdaptationResponse, ExperimentStatusResponse } from "../../types/api";
import {
  EmptyState,
  ErrorState,
  LabCard,
  LoadingState,
  MetricTile,
  SectionHeader,
  StatusBadge,
  formatFlops,
  formatPct,
} from "../ui/Primitives";

const STRATEGY_COLORS: Record<string, string> = {
  noop: "#5D667A",
  tta_tent: "#D99B26",
  ewc: "#8B7CF6",
  lwf: "#A855F7",
  experience_replay: "#4F86F7",
  der_pp: "#2BB673",
  agem: "#38BDF8",
  buffer_realignment: "#E05A6D",
  naive_finetune: "#94A3B8",
};

export function ControllerPanel({
  jobs,
  selectedJobId,
  onSelectJob,
  onNavigate,
}: {
  jobs: ExperimentStatusResponse[];
  selectedJobId: string | null;
  onSelectJob: (id: string) => void;
  onNavigate: (tab: string) => void;
}) {
  const [data, setData] = useState<AdaptationResponse | null>(null);
  const [selectedDecision, setSelectedDecision] = useState<AdaptationDecisionItem | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadAdaptation = async (jobId: string) => {
    setLoading(true);
    setError(null);
    try {
      const resp = await api.getExperimentAdaptation(jobId);
      setData(resp);
      setSelectedDecision(resp.decisions[resp.decisions.length - 1] ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load controller decisions.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (selectedJobId) void loadAdaptation(selectedJobId);
  }, [selectedJobId]);

  const completedJobs = jobs.filter((j) => j.status === "completed");
  const countChartData = Object.entries(data?.strategy_counts ?? {}).map(([strategy, count]) => ({
    strategy,
    count,
  }));

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Adaptive Learning Controller"
        title="Causal Strategy Selection & Decision Inspection"
        description="Audit every strategy choice made by the adaptive controller alongside its exact causal state inputs, memory utilization, charged FLOP cost, and human-readable justification."
        actions={
          completedJobs.length > 0 && (
            <select
              value={selectedJobId ?? ""}
              onChange={(e) => onSelectJob(e.target.value)}
              className="rounded border border-lab-border bg-lab-elevated px-3 py-1.5 font-mono text-xs text-lab-text focus:border-lab-blue focus:outline-none"
            >
              {completedJobs.map((j) => (
                <option key={j.job_id} value={j.job_id}>
                  {j.name} ({j.job_id})
                </option>
              ))}
            </select>
          )
        }
      />

      {!selectedJobId && (
        <EmptyState
          title="No Completed Experiment Selected"
          description="Run an experiment in the Continual Learning Laboratory to inspect step-by-step controller decisions and causal justifications."
          action={
            <button
              onClick={() => onNavigate("lab")}
              className="rounded-md bg-lab-blue px-4 py-2 text-xs font-medium text-white hover:bg-lab-blue/90"
            >
              Run an Experiment
            </button>
          }
        />
      )}

      {selectedJobId && loading && <LoadingState message="Loading controller decision log..." />}
      {selectedJobId && error && <ErrorState message={error} onRetry={() => void loadAdaptation(selectedJobId)} />}

      {selectedJobId && !loading && !error && data && (
        <>
          <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
            <MetricTile
              label="Active Controller"
              value={data.controller_type}
              sublabel={`Latest strategy: ${data.current_strategy ?? "—"}`}
              tone="blue"
            />
            <MetricTile
              label="Memory Budget"
              value={`${data.memory_budget_capacity ?? 0} samples`}
              sublabel={`Peak footprint: ${(data.peak_memory_mb ?? 0).toFixed(3)} MB`}
              tone="violet"
            />
            <MetricTile
              label="Model Compute"
              value={formatFlops(data.total_model_flops)}
              sublabel={`Controller sensing: ${formatFlops(data.total_controller_flops)}`}
              tone="emerald"
            />
            <MetricTile
              label="Controller Overhead"
              value={formatPct(data.controller_overhead_ratio)}
              sublabel="Fraction of total charged FLOPs"
              tone={(data.controller_overhead_ratio ?? 0) > 0.2 ? "amber" : "default"}
            />
          </div>

          <div className="grid gap-4 lg:grid-cols-5">
            <LabCard
              title="Strategy Portfolio Utilization"
              subtitle="Number of stream steps routed to each strategy"
              className="lg:col-span-2"
            >
              <div className="mb-3 flex flex-wrap gap-1.5">
                {data.available_strategies.map((s) => (
                  <StatusBadge key={s} label={s} tone="neutral" />
                ))}
              </div>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={countChartData} layout="vertical" margin={{ top: 4, right: 16, left: 10, bottom: 4 }}>
                    <CartesianGrid stroke="#1E2636" strokeDasharray="3 3" horizontal={false} />
                    <XAxis type="number" stroke="#6E788E" tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="strategy" stroke="#8C96AA" width={115} tick={{ fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: "#11151E", borderColor: "#222A3A", fontSize: 11 }} />
                    <Bar dataKey="count" name="Steps Selected" radius={[0, 3, 3, 0]}>
                      {countChartData.map((entry) => (
                        <Cell key={entry.strategy} fill={STRATEGY_COLORS[entry.strategy] || "#4F86F7"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </LabCard>

            <LabCard
              title="Decision Inspector — Why Was This Strategy Chosen?"
              subtitle={
                selectedDecision
                  ? `Step ${selectedDecision.step} · Selected: ${selectedDecision.strategy_name}`
                  : "Click any step in the timeline below"
              }
              className="lg:col-span-3"
            >
              {selectedDecision ? (
                <div className="space-y-4">
                  <div className="flex items-start gap-2.5 rounded-md border border-lab-blue/30 bg-lab-blue/5 p-3.5">
                    <BrainCircuit className="mt-0.5 h-4 w-4 shrink-0 text-lab-blue" />
                    <div className="text-xs leading-relaxed text-lab-text">
                      <div className="font-mono text-[11px] uppercase tracking-wider text-lab-blue">
                        Logged Controller Justification
                      </div>
                      <p className="mt-1">{selectedDecision.justification}</p>
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
                    <div className="rounded border border-lab-border bg-lab-bg/70 p-2.5">
                      <div className="font-mono text-[10px] text-lab-muted">SHIFT SIGNAL</div>
                      <div className="mt-1 font-mono text-xs text-lab-text">
                        {selectedDecision.inputs.shift_type ?? "none"} (sev {selectedDecision.inputs.shift_severity ?? 0})
                      </div>
                    </div>
                    <div className="rounded border border-lab-border bg-lab-bg/70 p-2.5">
                      <div className="font-mono text-[10px] text-lab-muted">RECENT ACCURACY</div>
                      <div className="mt-1 font-mono text-xs text-lab-text">
                        {formatPct(selectedDecision.inputs.recent_accuracy)}
                      </div>
                    </div>
                    <div className="rounded border border-lab-border bg-lab-bg/70 p-2.5">
                      <div className="font-mono text-[10px] text-lab-muted">ENTROPY / EPISTEMIC</div>
                      <div className="mt-1 font-mono text-xs text-lab-text">
                        {selectedDecision.inputs.predictive_entropy?.toFixed(3) ?? "—"} /{" "}
                        {selectedDecision.inputs.epistemic_uncertainty?.toFixed(3) ?? "—"}
                      </div>
                    </div>
                    <div className="rounded border border-lab-border bg-lab-bg/70 p-2.5">
                      <div className="font-mono text-[10px] text-lab-muted">RETENTION PROBE</div>
                      <div className="mt-1 font-mono text-xs text-lab-text">
                        {formatPct(selectedDecision.inputs.retention_probe_accuracy)} (drop{" "}
                        {formatPct(selectedDecision.inputs.retention_drop)})
                      </div>
                    </div>
                    <div className="rounded border border-lab-border bg-lab-bg/70 p-2.5">
                      <div className="font-mono text-[10px] text-lab-muted">MEMORY OCCUPANCY</div>
                      <div className="mt-1 font-mono text-xs text-lab-text">
                        {selectedDecision.inputs.memory_samples ?? 0} samples (
                        {formatPct(selectedDecision.inputs.memory_utilization)})
                      </div>
                    </div>
                    <div className="rounded border border-lab-border bg-lab-bg/70 p-2.5">
                      <div className="font-mono text-[10px] text-lab-muted">STEP FLOP COST</div>
                      <div className="mt-1 font-mono text-xs text-lab-text">
                        {formatFlops(selectedDecision.step_model_flops + selectedDecision.step_controller_flops)}
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="py-8 text-xs text-lab-muted">No decisions recorded yet.</div>
              )}
            </LabCard>
          </div>

          <LabCard
            title="Adaptation Decision Timeline"
            subtitle="Select any row to inspect exact causal controller inputs at decision time"
          >
            <div className="max-h-72 overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-lab-surface">
                  <tr className="border-b border-lab-border font-mono text-[10px] uppercase tracking-wider text-lab-muted">
                    <th className="py-2 pr-3">Step</th>
                    <th className="py-2 pr-3">Selected Strategy</th>
                    <th className="py-2 pr-3">Shift Input</th>
                    <th className="py-2 pr-3">Recent Acc</th>
                    <th className="py-2">Justification</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-lab-borderSoft">
                  {data.decisions.map((d) => {
                    const active = selectedDecision?.step === d.step;
                    return (
                      <tr
                        key={d.step}
                        onClick={() => setSelectedDecision(d)}
                        className={`cursor-pointer transition ${
                          active ? "bg-lab-blue/10" : "hover:bg-lab-elevated/50"
                        }`}
                      >
                        <td className="py-2 pr-3 font-mono text-lab-muted">{d.step}</td>
                        <td className="py-2 pr-3">
                          <span
                            className="inline-flex items-center gap-1.5 font-mono text-[11px] font-medium"
                            style={{ color: STRATEGY_COLORS[d.strategy_name] || "#E6EAF2" }}
                          >
                            <span
                              className="h-2 w-2 rounded-full"
                              style={{ backgroundColor: STRATEGY_COLORS[d.strategy_name] || "#E6EAF2" }}
                            />
                            {d.strategy_name}
                          </span>
                        </td>
                        <td className="py-2 pr-3 font-mono text-[11px] text-lab-muted">
                          {d.inputs.shift_detected ? d.inputs.shift_type : "none"}
                        </td>
                        <td className="py-2 pr-3 font-mono tabular-nums text-lab-text">
                          {formatPct(d.inputs.recent_accuracy)}
                        </td>
                        <td className="py-2 text-lab-muted">{d.justification}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </LabCard>
        </>
      )}
    </div>
  );
}
