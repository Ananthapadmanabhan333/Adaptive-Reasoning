import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../../api/client";
import type { ExperimentResultsResponse, ExperimentStatusResponse } from "../../types/api";
import {
  EmptyState,
  ErrorState,
  LabCard,
  LoadingState,
  MetricTile,
  SectionHeader,
  formatPct,
} from "../ui/Primitives";

const PROBE_COLORS = ["#4F86F7", "#8B7CF6", "#2BB673", "#D99B26", "#E05A6D", "#38BDF8"];

export function ForgettingPanel({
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
  const [results, setResults] = useState<ExperimentResultsResponse | null>(null);
  const [archivedList, setArchivedList] = useState<string[]>([]);
  const [selectedArchive, setSelectedArchive] = useState<string>("");
  const [archiveData, setArchiveData] = useState<{
    summary: Record<string, unknown>;
    steps: Record<string, unknown>[];
  } | null>(null);
  const [mode, setMode] = useState<"live" | "archived">("live");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .listArchivedRuns("benchmarks")
      .then((r) => {
        setArchivedList(r.runs);
        const preferred =
          r.runs.find((n) => n.includes("rotated_mnist__adaptive_dt__seed11")) ||
          r.runs.find((n) => n.includes("composite_multiregime__adaptive_dt__seed11")) ||
          r.runs[0] ||
          "";
        setSelectedArchive(preferred);
        if (!selectedJobId && preferred) {
          setMode("archived");
        }
      })
      .catch(() => {});
  }, [selectedJobId]);

  useEffect(() => {
    if (mode === "live" && selectedJobId) {
      setLoading(true);
      setError(null);
      api
        .getExperimentResults(selectedJobId)
        .then(setResults)
        .catch((e) => setError(e instanceof Error ? e.message : "Failed to load experiment results."))
        .finally(() => setLoading(false));
    } else if (mode === "archived" && selectedArchive) {
      setLoading(true);
      setError(null);
      api
        .getArchivedRun("benchmarks", selectedArchive)
        .then((d) => setArchiveData({ summary: d.summary, steps: d.steps }))
        .catch((e) => setError(e instanceof Error ? e.message : "Failed to load archived run."))
        .finally(() => setLoading(false));
    }
  }, [mode, selectedJobId, selectedArchive]);

  const completedJobs = jobs.filter((j) => j.status === "completed");
  const activeEval =
    mode === "live"
      ? results?.evaluation
      : archiveData
        ? (archiveData.summary as unknown as ExperimentResultsResponse["evaluation"])
        : null;

  const stepsData = mode === "live" ? results?.steps ?? [] : archiveData?.steps ?? [];

  // Extract probe keys when inspecting a live job with full per-probe step trajectories
  const probeKeys =
    mode === "live" && results?.steps
      ? Array.from(
          new Set(
            results.steps.flatMap((s) => Object.keys(s.probe_accuracies ?? {}))
          )
        )
      : [];

  const flattenedProbeCurve =
    mode === "live" && results?.steps
      ? results.steps
          .filter((s) => s.probe_accuracies && Object.keys(s.probe_accuracies).length > 0)
          .map((s) => ({
            step: s.step,
            prequential_accuracy: s.prequential_accuracy,
            ...(s.probe_accuracies ?? {}),
          }))
      : stepsData.filter((s) => s.first_task_probe_accuracy !== null && s.first_task_probe_accuracy !== undefined);

  const finalProbeBar = Object.entries(activeEval?.final_probe_accuracies ?? {}).map(([probe, acc]) => ({
    probe: probe.replace("probe_", ""),
    accuracy: Number(acc),
  }));

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Catastrophic Forgetting Analysis"
        title="Task-Wise Retention, Forgetting Curves & Backward Transfer"
        description="Inspect retention trajectories over time across held-out clean evaluation probes, comparing live session jobs or any of the 838 archived multi-seed runs."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded border border-lab-border bg-lab-elevated p-0.5 text-xs">
              <button
                onClick={() => setMode("live")}
                className={`rounded px-2.5 py-1 ${mode === "live" ? "bg-lab-blue text-white" : "text-lab-muted"}`}
              >
                Live Session ({completedJobs.length})
              </button>
              <button
                onClick={() => setMode("archived")}
                className={`rounded px-2.5 py-1 ${mode === "archived" ? "bg-lab-blue text-white" : "text-lab-muted"}`}
              >
                Archived Lab Runs
              </button>
            </div>
            {mode === "live" && completedJobs.length > 0 && (
              <select
                value={selectedJobId ?? ""}
                onChange={(e) => onSelectJob(e.target.value)}
                className="rounded border border-lab-border bg-lab-elevated px-2.5 py-1.5 font-mono text-xs text-lab-text"
              >
                {completedJobs.map((j) => (
                  <option key={j.job_id} value={j.job_id}>
                    {j.name} ({j.job_id})
                  </option>
                ))}
              </select>
            )}
            {mode === "archived" && archivedList.length > 0 && (
              <select
                value={selectedArchive}
                onChange={(e) => setSelectedArchive(e.target.value)}
                className="max-w-xs rounded border border-lab-border bg-lab-elevated px-2.5 py-1.5 font-mono text-xs text-lab-text"
              >
                {archivedList.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            )}
          </div>
        }
      />

      {mode === "live" && !selectedJobId && (
        <EmptyState
          title="No Live Job Selected"
          description="Switch to 'Archived Lab Runs' above to inspect real completed benchmark trajectories immediately, or execute a new run in the Continual Learning Laboratory."
          action={
            <button
              onClick={() => setMode("archived")}
              className="rounded-md bg-lab-blue px-4 py-2 text-xs font-medium text-white"
            >
              Inspect Archived Runs
            </button>
          }
        />
      )}

      {loading && <LoadingState message="Loading forgetting and retention trajectories..." />}
      {error && <ErrorState message={error} />}

      {!loading && !error && activeEval && (
        <>
          <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-5">
            <MetricTile label="Final Retention (A_T)" value={formatPct(activeEval.final_average_retention_accuracy)} tone="emerald" />
            <MetricTile label="Prev-Task Retention" value={formatPct(activeEval.previous_task_retention)} tone="blue" />
            <MetricTile
              label="Forgetting (F_T)"
              value={formatPct(activeEval.forgetting_measure)}
              sublabel="Lower is better"
              tone={activeEval.forgetting_measure > 0.25 ? "rose" : "emerald"}
            />
            <MetricTile
              label="Backward Transfer"
              value={`${(activeEval.backward_transfer * 100).toFixed(1)}%`}
              sublabel="Negative = forgetting"
              tone={activeEval.backward_transfer < -0.15 ? "amber" : "violet"}
            />
            <MetricTile label="Anytime Accuracy" value={formatPct(activeEval.anytime_average_accuracy)} />
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <LabCard
              title="Online Learning Curve (Prequential Accuracy)"
              subtitle="Step-by-step accuracy evaluated strictly before parameter updates"
            >
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={stepsData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                    <CartesianGrid stroke="#1E2636" strokeDasharray="3 3" />
                    <XAxis dataKey="step" stroke="#6E788E" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 1]} stroke="#6E788E" tick={{ fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: "#11151E", borderColor: "#222A3A", fontSize: 11 }} />
                    <Line type="monotone" dataKey="prequential_accuracy" name="Prequential Acc" stroke="#4F86F7" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </LabCard>

            <LabCard
              title="Knowledge Retention / Forgetting Curves"
              subtitle={
                mode === "live"
                  ? "Held-out evaluation probe accuracy per task/domain across steps"
                  : "Task-0 probe retention and mean probe accuracy across steps"
              }
            >
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={flattenedProbeCurve} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                    <CartesianGrid stroke="#1E2636" strokeDasharray="3 3" />
                    <XAxis dataKey="step" stroke="#6E788E" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 1]} stroke="#6E788E" tick={{ fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: "#11151E", borderColor: "#222A3A", fontSize: 11 }} />
                    {mode === "live" && probeKeys.length > 0 ? (
                      probeKeys.map((k, idx) => (
                        <Line
                          key={k}
                          type="monotone"
                          dataKey={k}
                          name={k.replace("probe_", "")}
                          stroke={PROBE_COLORS[idx % PROBE_COLORS.length]}
                          strokeWidth={1.8}
                          dot={false}
                        />
                      ))
                    ) : (
                      <>
                        <Line type="monotone" dataKey="first_task_probe_accuracy" name="Task-0 Retention" stroke="#E05A6D" strokeWidth={2} dot={false} />
                        <Line type="monotone" dataKey="mean_probe_accuracy" name="Mean Probe Acc" stroke="#2BB673" strokeWidth={2} dot={false} />
                      </>
                    )}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </LabCard>
          </div>

          {finalProbeBar.length > 0 && (
            <LabCard
              title="Final Task-Wise Accuracy Breakdown"
              subtitle="Accuracy on each held-out clean evaluation probe at stream completion"
            >
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={finalProbeBar} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid stroke="#1E2636" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="probe" stroke="#8C96AA" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 1]} stroke="#6E788E" tick={{ fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: "#11151E", borderColor: "#222A3A", fontSize: 11 }} />
                    <Bar dataKey="accuracy" name="Final Probe Accuracy" fill="#8B7CF6" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </LabCard>
          )}
        </>
      )}
    </div>
  );
}
