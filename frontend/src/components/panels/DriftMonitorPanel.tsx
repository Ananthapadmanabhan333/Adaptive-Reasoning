import React, { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Radio } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../../api/client";
import type { DriftMonitorResponse, DriftTimelinePoint, ExperimentStatusResponse } from "../../types/api";
import {
  EmptyState,
  ErrorState,
  LabCard,
  LoadingState,
  MetricTile,
  SectionHeader,
  StatusBadge,
  formatPct,
} from "../ui/Primitives";

export function DriftMonitorPanel({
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
  const [drift, setDrift] = useState<DriftMonitorResponse | null>(null);
  const [selectedAlert, setSelectedAlert] = useState<DriftTimelinePoint | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDrift = async (jobId: string) => {
    setLoading(true);
    setError(null);
    try {
      const resp = await api.getExperimentDrift(jobId);
      setDrift(resp);
      setSelectedAlert(resp.alerts.length > 0 ? resp.alerts[resp.alerts.length - 1] : resp.timeline[0] ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch drift telemetry.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (selectedJobId) {
      void loadDrift(selectedJobId);
    }
  }, [selectedJobId]);

  const completedJobs = jobs.filter((j) => j.status === "completed" || j.status === "running");

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Distribution Shift Monitor"
        title="Multi-Signal Drift Detection & Diagnostic Attribution"
        description="Inspect synchronized outputs from BBSD (KS + RBF MMD²), Label Prior JS + Novel Class detection, Page-Hinkley, River ADWIN, and predictive entropy monitoring."
        actions={
          completedJobs.length > 0 && (
            <select
              value={selectedJobId ?? ""}
              onChange={(e) => onSelectJob(e.target.value)}
              className="rounded border border-lab-border bg-lab-elevated px-3 py-1.5 font-mono text-xs text-lab-text focus:border-lab-blue focus:outline-none"
            >
              {completedJobs.map((j) => (
                <option key={j.job_id} value={j.job_id}>
                  {j.name} ({j.job_id}) · {j.status}
                </option>
              ))}
            </select>
          )
        }
      />

      {!selectedJobId && (
        <EmptyState
          title="No Live Experiment Selected"
          description="Execute an experiment in the Continual Learning Laboratory to inspect live multi-detector drift signals, confidence changes, and alert explanations."
          action={
            <button
              onClick={() => onNavigate("lab")}
              className="rounded-md bg-lab-blue px-4 py-2 text-xs font-medium text-white hover:bg-lab-blue/90"
            >
              Open Continual Learning Lab
            </button>
          }
        />
      )}

      {selectedJobId && loading && <LoadingState message="Loading multi-detector shift telemetry..." />}
      {selectedJobId && error && <ErrorState message={error} onRetry={() => void loadDrift(selectedJobId)} />}

      {selectedJobId && !loading && !error && drift && (
        <>
          <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
            <MetricTile
              label="System Status"
              value={drift.current_status}
              sublabel={`Job ${drift.job_id}`}
              tone={drift.current_status.includes("Alert") ? "rose" : "emerald"}
            />
            <MetricTile
              label="Shift Alerts Logged"
              value={String(drift.total_alerts ?? drift.alerts.length)}
              sublabel={`Across ${drift.timeline.length} monitored steps`}
              tone="amber"
            />
            <MetricTile
              label="Mean Detection Delay"
              value={
                drift.mean_detection_delay !== null && drift.mean_detection_delay !== undefined
                  ? `${drift.mean_detection_delay.toFixed(2)} steps`
                  : "N/A"
              }
              sublabel="Steps from true shift to first alarm"
              tone="blue"
            />
            <MetricTile
              label="False Alarm Rate"
              value={formatPct(drift.false_alarm_rate)}
              sublabel="Stationary/noisy outside grace window"
              tone="violet"
            />
          </div>

          <LabCard
            title="Prediction Error, Calibrated Confidence & Shift Severity Timeline"
            subtitle="Vertical dashed lines mark steps where CompositeShiftDetector emitted a shift alert"
          >
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={drift.timeline} margin={{ top: 10, right: 16, bottom: 5, left: 0 }}>
                  <CartesianGrid stroke="#1E2636" strokeDasharray="3 3" />
                  <XAxis dataKey="step" stroke="#6E788E" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#6E788E" tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: "#11151E", borderColor: "#222A3A", fontSize: 11 }} />
                  {drift.alerts.map((a) => (
                    <ReferenceLine key={a.step} x={a.step} stroke="#E05A6D" strokeDasharray="2 3" strokeOpacity={0.55} />
                  ))}
                  <Line type="monotone" dataKey="prediction_error" name="Prediction Error" stroke="#E05A6D" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="calibrated_confidence" name="Calibrated Confidence" stroke="#4F86F7" strokeWidth={1.8} dot={false} />
                  <Line type="monotone" dataKey="predictive_entropy" name="Predictive Entropy" stroke="#8B7CF6" strokeWidth={1.5} dot={false} />
                  <Line type="monotone" dataKey="severity" name="Shift Severity" stroke="#D99B26" strokeWidth={1.5} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </LabCard>

          <div className="grid gap-4 lg:grid-cols-5">
            <LabCard
              title="Detection Alert History"
              subtitle="Click any alert to inspect per-detector evidence"
              className="lg:col-span-2"
            >
              {drift.alerts.length === 0 ? (
                <div className="flex items-center gap-2 py-8 text-xs text-lab-muted">
                  <CheckCircle2 className="h-4 w-4 text-lab-emerald" />
                  No distribution shift alarms triggered during this run.
                </div>
              ) : (
                <div className="max-h-80 space-y-2 overflow-y-auto pr-1">
                  {drift.alerts.map((al) => {
                    const active = selectedAlert?.step === al.step;
                    return (
                      <button
                        key={al.step}
                        onClick={() => setSelectedAlert(al)}
                        className={`w-full rounded-md border p-3 text-left transition ${
                          active
                            ? "border-lab-blue bg-lab-elevated"
                            : "border-lab-border bg-lab-bg/60 hover:border-lab-border/80 hover:bg-lab-elevated/50"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono text-xs font-medium text-lab-text">
                            Step {al.step}
                          </span>
                          <StatusBadge
                            label={al.estimated_shift_type}
                            tone={al.estimated_shift_type === "concept" ? "rose" : al.estimated_shift_type === "label" ? "violet" : "amber"}
                          />
                        </div>
                        <p className="mt-1.5 line-clamp-2 text-[11px] leading-relaxed text-lab-muted">
                          {al.diagnostic_note}
                        </p>
                      </button>
                    );
                  })}
                </div>
              )}
            </LabCard>

            <LabCard
              title="Why Was This Shift Detected?"
              subtitle={
                selectedAlert
                  ? `Step ${selectedAlert.step} · Estimated category: ${selectedAlert.estimated_shift_type}`
                  : "Select an alert or step from the history"
              }
              className="lg:col-span-3"
            >
              {selectedAlert ? (
                <div className="space-y-4">
                  <div className="flex items-start gap-2.5 rounded-md border border-lab-border bg-lab-elevated/60 p-3.5 text-xs leading-relaxed text-lab-text">
                    {selectedAlert.detected ? (
                      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-lab-amber" />
                    ) : (
                      <Radio className="mt-0.5 h-4 w-4 shrink-0 text-lab-emerald" />
                    )}
                    <div>
                      <div className="font-medium">{selectedAlert.diagnostic_note}</div>
                      <div className="mt-1 font-mono text-[11px] text-lab-muted">
                        Confidence: {(selectedAlert.confidence * 100).toFixed(1)}% · Severity:{" "}
                        {selectedAlert.severity.toFixed(2)}
                        {selectedAlert.novel_classes?.length > 0 &&
                          ` · Novel Classes: [${selectedAlert.novel_classes.join(", ")}]`}
                      </div>
                    </div>
                  </div>

                  <div className="grid gap-2.5 sm:grid-cols-2">
                    {Object.entries(selectedAlert.detectors || {}).map(([name, d]) => (
                      <div
                        key={name}
                        className="rounded-md border border-lab-border bg-lab-bg/70 p-3"
                      >
                        <div className="flex items-center justify-between">
                          <span className="font-mono text-xs font-medium text-lab-text">{name}</span>
                          <StatusBadge
                            label={d.detected ? "Triggered" : "Nominal"}
                            tone={d.detected ? "rose" : "neutral"}
                          />
                        </div>
                        <div className="mt-2 font-mono text-[11px] text-lab-muted">
                          conf={d.confidence.toFixed(2)} · sev={d.severity.toFixed(2)}
                        </div>
                        <pre className="mt-1.5 overflow-x-auto text-[10px] text-lab-subtle">
                          {JSON.stringify(d.details)}
                        </pre>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="py-8 text-xs text-lab-muted">No detector diagnostics available.</div>
              )}
            </LabCard>
          </div>
        </>
      )}
    </div>
  );
}
