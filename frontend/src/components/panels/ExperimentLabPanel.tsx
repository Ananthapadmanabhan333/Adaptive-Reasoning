import React, { useEffect, useState } from "react";
import { ArrowUpRight, Loader2, Play, Terminal } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../../api/client";
import type {
  DatasetInfo,
  ExperimentCreateRequest,
  ExperimentResultsResponse,
  ExperimentStatusResponse,
} from "../../types/api";
import {
  ErrorState,
  LabCard,
  MetricTile,
  SectionHeader,
  StatusBadge,
  formatFlops,
  formatPct,
} from "../ui/Primitives";

export function ExperimentLabPanel({
  datasets,
  jobs,
  activeJobId,
  onJobCreated,
  onSelectJob,
  onRefreshJobs,
  onNavigate,
}: {
  datasets: DatasetInfo[];
  jobs: ExperimentStatusResponse[];
  activeJobId: string | null;
  onJobCreated: (job: ExperimentStatusResponse) => void;
  onSelectJob: (jobId: string) => void;
  onRefreshJobs: () => Promise<void>;
  onNavigate: (tab: string) => void;
}) {
  const [form, setForm] = useState<ExperimentCreateRequest>({
    name: "adaptive_multiregime_exp",
    dataset: "synthetic_gaussian",
    scenario: "composite",
    architecture: "mlp",
    controller_type: "rule_based",
    learning_strategy: "der_pp",
    memory_capacity: 300,
    memory_selection: "class_balanced",
    num_tasks: 3,
    num_steps: 48,
    batch_size: 32,
    shift_intensity: 1.6,
    label_noise_rate: 0.0,
    decision_frequency: 2,
    max_total_flops: null,
    seed: 42,
  });

  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [liveStatus, setLiveStatus] = useState<ExperimentStatusResponse | null>(null);
  const [liveResults, setLiveResults] = useState<ExperimentResultsResponse | null>(null);

  const stagedIds = new Set(datasets.filter((d) => d.staged).map((d) => d.id));

  // Poll active experiment while queued or running
  useEffect(() => {
    if (!activeJobId) {
      setLiveStatus(null);
      setLiveResults(null);
      return;
    }

    let cancelled = false;
    const poll = async () => {
      try {
        const [st, res] = await Promise.all([
          api.getExperimentStatus(activeJobId),
          api.getExperimentResults(activeJobId),
        ]);
        if (cancelled) return;
        setLiveStatus(st);
        setLiveResults(res);
        if (st.status === "completed" || st.status === "failed") {
          await onRefreshJobs();
        }
      } catch {
        // Handled cleanly via UI state
      }
    };

    void poll();
    const timer = window.setInterval(() => {
      if (liveStatus?.status === "completed" || liveStatus?.status === "failed") return;
      void poll();
    }, 650);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeJobId, liveStatus?.status]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setSubmitError(null);
    try {
      const created = await api.createExperiment(form);
      setLiveStatus(created);
      setLiveResults(null);
      onJobCreated(created);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : "Failed to launch experiment.");
    } finally {
      setSubmitting(false);
    }
  };

  const chartData =
    liveResults?.status === "completed" && liveResults.steps
      ? liveResults.steps
      : (liveResults?.live_steps ?? []);

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Continual Learning Laboratory"
        title="Configure & Execute Live PyTorch Experiments"
        description="Launch real, validated continual learning runs on the FastAPI backend. Inputs are strictly schema-validated (zero arbitrary code execution) and full telemetry streams back in real time."
      />

      {submitError && <ErrorState message={submitError} />}

      <div className="grid gap-5 lg:grid-cols-12">
        {/* Configuration Workbench */}
        <LabCard
          title="Experiment Configuration"
          subtitle="All parameters map directly to validated ExperimentConfig schemas"
          className="lg:col-span-5"
        >
          <form onSubmit={handleSubmit} className="space-y-3.5 text-xs">
            <label className="block space-y-1">
              <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">Run Name</span>
              <input
                type="text"
                required
                pattern="^[a-zA-Z0-9_\-\s]+$"
                value={form.name}
                onChange={(e) => setForm({ ...form, name: e.target.value })}
                className="w-full rounded border border-lab-border bg-lab-elevated px-2.5 py-2 font-mono text-xs text-lab-text focus:border-lab-blue focus:outline-none"
              />
            </label>

            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">Dataset</span>
                <select
                  value={form.dataset}
                  onChange={(e) => {
                    const ds = e.target.value as ExperimentCreateRequest["dataset"];
                    setForm({
                      ...form,
                      dataset: ds,
                      architecture: ds === "split_cifar100" ? "cnn" : "mlp",
                      scenario: ds === "split_cifar100" ? "class_il" : ds.includes("mnist") ? "domain_il" : form.scenario,
                    });
                  }}
                  className="w-full rounded border border-lab-border bg-lab-elevated px-2.5 py-2 text-xs text-lab-text focus:border-lab-blue focus:outline-none"
                >
                  <option value="synthetic_gaussian">Synthetic World (16D)</option>
                  <option value="sea">SEA Concepts (3D)</option>
                  <option value="rotating_hyperplane">Rotating Hyperplane</option>
                  <option value="rotated_mnist" disabled={!stagedIds.has("rotated_mnist")}>
                    Rotated MNIST {stagedIds.has("rotated_mnist") ? "" : "(Unstaged)"}
                  </option>
                  <option value="permuted_mnist" disabled={!stagedIds.has("permuted_mnist")}>
                    Permuted MNIST {stagedIds.has("permuted_mnist") ? "" : "(Unstaged)"}
                  </option>
                  <option value="split_cifar100" disabled={!stagedIds.has("split_cifar100")}>
                    Split CIFAR-100 {stagedIds.has("split_cifar100") ? "" : "(Unstaged)"}
                  </option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">Shift Scenario</span>
                <select
                  value={form.scenario}
                  onChange={(e) =>
                    setForm({ ...form, scenario: e.target.value as ExperimentCreateRequest["scenario"] })
                  }
                  className="w-full rounded border border-lab-border bg-lab-elevated px-2.5 py-2 text-xs text-lab-text focus:border-lab-blue focus:outline-none"
                >
                  <option value="composite">Composite Multi-Regime</option>
                  <option value="abrupt">Abrupt Shift</option>
                  <option value="gradual">Gradual Shift</option>
                  <option value="recurring">Recurring Shift</option>
                  <option value="class_il">Class-IL</option>
                  <option value="domain_il">Domain-IL</option>
                  <option value="task_il">Task-IL (Task ID Exposed)</option>
                  <option value="stationary">Stationary (No Shift)</option>
                </select>
              </label>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">Controller</span>
                <select
                  value={form.controller_type}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      controller_type: e.target.value as ExperimentCreateRequest["controller_type"],
                    })
                  }
                  className="w-full rounded border border-lab-border bg-lab-elevated px-2.5 py-2 text-xs text-lab-text focus:border-lab-blue focus:outline-none"
                >
                  <option value="rule_based">Adaptive Rule-Based (DT)</option>
                  <option value="bandit">Adaptive Bandit (EXP3)</option>
                  <option value="fixed">Fixed Single Strategy</option>
                  <option value="periodic">Periodic Retraining</option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">
                  {form.controller_type === "fixed" || form.controller_type === "periodic"
                    ? "Fixed Strategy"
                    : "Base Strategy"}
                </span>
                <select
                  value={form.learning_strategy}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      learning_strategy: e.target.value as ExperimentCreateRequest["learning_strategy"],
                    })
                  }
                  className="w-full rounded border border-lab-border bg-lab-elevated px-2.5 py-2 text-xs text-lab-text focus:border-lab-blue focus:outline-none"
                >
                  <option value="der_pp">DER++ (Replay + Logits)</option>
                  <option value="experience_replay">Experience Replay (ER)</option>
                  <option value="ewc">Online EWC</option>
                  <option value="lwf">Learning w/o Forgetting</option>
                  <option value="agem">A-GEM</option>
                  <option value="naive_finetune">Naive Fine-Tuning</option>
                  <option value="tta_tent">Tent TTA (Norm-Only)</option>
                  <option value="buffer_realignment">Buffer Realignment</option>
                </select>
              </label>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <label className="space-y-1">
                <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">Memory Cap</span>
                <input
                  type="number"
                  min={0}
                  max={2000}
                  step={50}
                  value={form.memory_capacity}
                  onChange={(e) => setForm({ ...form, memory_capacity: Number(e.target.value) })}
                  className="w-full rounded border border-lab-border bg-lab-elevated px-2 py-1.5 font-mono text-xs text-lab-text"
                />
              </label>
              <label className="space-y-1">
                <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">Tasks</span>
                <input
                  type="number"
                  min={1}
                  max={5}
                  value={form.num_tasks}
                  onChange={(e) => setForm({ ...form, num_tasks: Number(e.target.value) })}
                  className="w-full rounded border border-lab-border bg-lab-elevated px-2 py-1.5 font-mono text-xs text-lab-text"
                />
              </label>
              <label className="space-y-1">
                <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">Steps</span>
                <input
                  type="number"
                  min={12}
                  max={100}
                  value={form.num_steps}
                  onChange={(e) => setForm({ ...form, num_steps: Number(e.target.value) })}
                  className="w-full rounded border border-lab-border bg-lab-elevated px-2 py-1.5 font-mono text-xs text-lab-text"
                />
              </label>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <label className="space-y-1">
                <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">Decision Freq</span>
                <input
                  type="number"
                  min={1}
                  max={10}
                  value={form.decision_frequency}
                  onChange={(e) => setForm({ ...form, decision_frequency: Number(e.target.value) })}
                  className="w-full rounded border border-lab-border bg-lab-elevated px-2 py-1.5 font-mono text-xs text-lab-text"
                />
              </label>
              <label className="space-y-1">
                <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">Noise Rate</span>
                <input
                  type="number"
                  min={0}
                  max={0.4}
                  step={0.05}
                  value={form.label_noise_rate}
                  onChange={(e) => setForm({ ...form, label_noise_rate: Number(e.target.value) })}
                  className="w-full rounded border border-lab-border bg-lab-elevated px-2 py-1.5 font-mono text-xs text-lab-text"
                />
              </label>
              <label className="space-y-1">
                <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">Seed</span>
                <input
                  type="number"
                  min={0}
                  max={100000}
                  value={form.seed}
                  onChange={(e) => setForm({ ...form, seed: Number(e.target.value) })}
                  className="w-full rounded border border-lab-border bg-lab-elevated px-2 py-1.5 font-mono text-xs text-lab-text"
                />
              </label>
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="mt-2 inline-flex w-full items-center justify-center gap-2 rounded-md bg-lab-blue px-4 py-2.5 text-xs font-semibold text-white transition hover:bg-lab-blue/90 disabled:opacity-50"
            >
              {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              {submitting ? "Submitting Job..." : "Execute Real PyTorch Experiment"}
            </button>
          </form>
        </LabCard>

        {/* Execution Progress & Live Results */}
        <div className="space-y-4 lg:col-span-7">
          <LabCard
            title="Live Execution Telemetry"
            subtitle={liveStatus ? `Job ${liveStatus.job_id} · ${liveStatus.name}` : "Submit a configuration or select a previous run below"}
            rightSlot={
              liveStatus && (
                <StatusBadge
                  label={liveStatus.status.toUpperCase()}
                  tone={
                    liveStatus.status === "completed"
                      ? "emerald"
                      : liveStatus.status === "failed"
                        ? "rose"
                        : "blue"
                  }
                />
              )
            }
          >
            {liveStatus ? (
              <div className="space-y-4">
                <div>
                  <div className="mb-1.5 flex justify-between font-mono text-[11px] text-lab-muted">
                    <span>
                      Step {liveStatus.current_step} / {liveStatus.total_steps}
                    </span>
                    <span>
                      {liveStatus.progress_pct.toFixed(1)}% · {liveStatus.elapsed_s.toFixed(2)}s
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded bg-lab-elevated">
                    <div
                      className="h-full bg-lab-blue transition-all duration-300"
                      style={{ width: `${liveStatus.progress_pct}%` }}
                    />
                  </div>
                </div>

                {liveStatus.error && <ErrorState message={liveStatus.error} />}

                {liveResults?.evaluation && (
                  <>
                    <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                      <MetricTile
                        label="Anytime Acc"
                        value={formatPct(liveResults.evaluation.anytime_average_accuracy)}
                        tone="blue"
                      />
                      <MetricTile
                        label="Final Retention"
                        value={formatPct(liveResults.evaluation.final_average_retention_accuracy)}
                        tone="emerald"
                      />
                      <MetricTile
                        label="Forgetting"
                        value={formatPct(liveResults.evaluation.forgetting_measure)}
                        tone={liveResults.evaluation.forgetting_measure > 0.3 ? "rose" : "default"}
                      />
                      <MetricTile
                        label="Total FLOPs"
                        value={formatFlops(liveResults.evaluation.total_flops)}
                        sublabel={`${liveResults.evaluation.number_of_model_updates} updates`}
                        tone="violet"
                      />
                    </div>

                    <div className="flex flex-wrap gap-2">
                      <button
                        onClick={() => onNavigate("drift")}
                        className="inline-flex items-center gap-1 rounded border border-lab-border bg-lab-elevated px-3 py-1.5 text-xs text-lab-text hover:border-lab-blue/50"
                      >
                        Inspect Drift Monitor <ArrowUpRight className="h-3 w-3" />
                      </button>
                      <button
                        onClick={() => onNavigate("controller")}
                        className="inline-flex items-center gap-1 rounded border border-lab-border bg-lab-elevated px-3 py-1.5 text-xs text-lab-text hover:border-lab-blue/50"
                      >
                        Inspect Controller Decisions <ArrowUpRight className="h-3 w-3" />
                      </button>
                      <button
                        onClick={() => onNavigate("forgetting")}
                        className="inline-flex items-center gap-1 rounded border border-lab-border bg-lab-elevated px-3 py-1.5 text-xs text-lab-text hover:border-lab-blue/50"
                      >
                        Inspect Forgetting Curves <ArrowUpRight className="h-3 w-3" />
                      </button>
                    </div>
                  </>
                )}

                {chartData.length > 0 && (
                  <div className="h-52 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                        <CartesianGrid stroke="#1E2636" strokeDasharray="3 3" />
                        <XAxis dataKey="step" stroke="#6E788E" tick={{ fontSize: 11 }} />
                        <YAxis domain={[0, 1]} stroke="#6E788E" tick={{ fontSize: 11 }} />
                        <Tooltip contentStyle={{ backgroundColor: "#11151E", borderColor: "#222A3A", fontSize: 11 }} />
                        <Line
                          type="monotone"
                          dataKey="prequential_accuracy"
                          name="Prequential Accuracy"
                          stroke="#4F86F7"
                          strokeWidth={2}
                          dot={false}
                        />
                        <Line
                          type="monotone"
                          dataKey="ece"
                          name="ECE (Calibration Error)"
                          stroke="#D99B26"
                          strokeWidth={1.4}
                          dot={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </div>
            ) : (
              <div className="flex items-center gap-3 py-10 text-xs text-lab-muted">
                <Terminal className="h-4 w-4 text-lab-subtle" />
                Configure parameters on the left and click “Execute Real PyTorch Experiment” to start live streaming training.
              </div>
            )}
          </LabCard>

          <LabCard title="Session Experiment Queue" subtitle="Select any executed job to load its telemetry across all panels">
            {jobs.length === 0 ? (
              <div className="py-4 text-xs text-lab-muted">No experiments executed in this server session yet.</div>
            ) : (
              <div className="space-y-1.5">
                {jobs.map((j) => (
                  <button
                    key={j.job_id}
                    onClick={() => onSelectJob(j.job_id)}
                    className={`flex w-full items-center justify-between rounded border px-3 py-2 text-left text-xs transition ${
                      activeJobId === j.job_id
                        ? "border-lab-blue bg-lab-elevated"
                        : "border-lab-border bg-lab-bg/60 hover:bg-lab-elevated/50"
                    }`}
                  >
                    <div>
                      <span className="font-mono font-medium text-lab-text">{j.name}</span>
                      <span className="ml-2 font-mono text-[11px] text-lab-muted">
                        {String(j.config_summary.dataset)} · {String(j.config_summary.scenario)} ·{" "}
                        {String(j.config_summary.controller_type)}
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-[11px] text-lab-muted">{j.elapsed_s.toFixed(1)}s</span>
                      <StatusBadge
                        label={j.status}
                        tone={j.status === "completed" ? "emerald" : j.status === "failed" ? "rose" : "blue"}
                      />
                    </div>
                  </button>
                ))}
              </div>
            )}
          </LabCard>
        </div>
      </div>
    </div>
  );
}
