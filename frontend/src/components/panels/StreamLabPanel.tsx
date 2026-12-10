import React, { useEffect, useState } from "react";
import { Pause, Play, RefreshCw } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { api } from "../../api/client";
import type { StreamPreviewResponse } from "../../types/api";
import {
  ErrorState,
  LabCard,
  LoadingState,
  MetricTile,
  SectionHeader,
  StatusBadge,
} from "../ui/Primitives";

const SCENARIOS = [
  { id: "composite", label: "Composite Multi-Regime" },
  { id: "abrupt", label: "Abrupt Shift" },
  { id: "gradual", label: "Gradual Shift" },
  { id: "recurring", label: "Recurring Shift" },
  { id: "class_il", label: "Class-Incremental (Class-IL)" },
  { id: "domain_il", label: "Domain-Incremental (Domain-IL)" },
  { id: "stationary", label: "Stationary (Control)" },
];

const DATASETS = [
  { id: "synthetic_gaussian", label: "Controlled Synthetic World (16D)" },
  { id: "sea", label: "SEA Concepts (3D)" },
  { id: "rotating_hyperplane", label: "Rotating Hyperplane (10D)" },
];

const CLASS_COLORS = ["#4F86F7", "#8B7CF6", "#2BB673", "#D99B26", "#E05A6D", "#38BDF8"];

export function StreamLabPanel() {
  const [scenario, setScenario] = useState("composite");
  const [dataset, setDataset] = useState("synthetic_gaussian");
  const [shiftIntensity, setShiftIntensity] = useState(1.6);
  const [seed, setSeed] = useState(42);
  const [data, setData] = useState<StreamPreviewResponse | null>(null);
  const [stepIdx, setStepIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadStream = async () => {
    setLoading(true);
    setError(null);
    setPlaying(false);
    try {
      const resp = await api.previewStream({
        scenario,
        dataset,
        seed,
        shift_intensity: shiftIntensity,
      });
      setData(resp);
      setStepIdx(0);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load stream preview.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadStream();
  }, [scenario, dataset, shiftIntensity, seed]);

  useEffect(() => {
    if (!playing || !data) return;
    const timer = window.setInterval(() => {
      setStepIdx((prev) => {
        if (prev + 1 >= data.stages.length) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 450);
    return () => window.clearInterval(timer);
  }, [playing, data]);

  const currentStage = data?.stages[stepIdx] ?? null;
  const initialStage = data?.stages[0] ?? null;
  const shiftSteps = data?.stages.filter((s) => s.shift_occurred).map((s) => s.step) ?? [];

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Live Data Stream Laboratory"
        title="Sequential Distribution Geometry & Shift Dynamics"
        description="Inspect real 2D PCA projections of incoming data batches against the initial reference distribution across abrupt, gradual, recurring, and class-incremental regimes."
        actions={
          <button
            onClick={() => void loadStream()}
            className="inline-flex items-center gap-1.5 rounded-md border border-lab-border bg-lab-elevated px-3 py-1.5 text-xs font-medium text-lab-text hover:border-lab-blue/50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Regenerate Stream
          </button>
        }
      />

      {/* Stream Controls */}
      <LabCard>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <label className="space-y-1.5 text-xs">
            <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">
              Benchmark Scenario
            </span>
            <select
              value={scenario}
              onChange={(e) => setScenario(e.target.value)}
              className="w-full rounded border border-lab-border bg-lab-elevated px-2.5 py-2 text-xs text-lab-text focus:border-lab-blue focus:outline-none"
            >
              {SCENARIOS.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>

          <label className="space-y-1.5 text-xs">
            <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">
              Stream Generator
            </span>
            <select
              value={dataset}
              onChange={(e) => setDataset(e.target.value)}
              className="w-full rounded border border-lab-border bg-lab-elevated px-2.5 py-2 text-xs text-lab-text focus:border-lab-blue focus:outline-none"
            >
              {DATASETS.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.label}
                </option>
              ))}
            </select>
          </label>

          <label className="space-y-1.5 text-xs">
            <div className="flex justify-between font-mono text-[10px] uppercase tracking-wider text-lab-muted">
              <span>Shift Intensity</span>
              <span className="text-lab-blue">{shiftIntensity.toFixed(1)}</span>
            </div>
            <input
              type="range"
              min={0.2}
              max={3.0}
              step={0.2}
              value={shiftIntensity}
              onChange={(e) => setShiftIntensity(Number(e.target.value))}
              className="w-full accent-lab-blue"
            />
          </label>

          <label className="space-y-1.5 text-xs">
            <span className="font-mono text-[10px] uppercase tracking-wider text-lab-muted">
              Random Seed
            </span>
            <input
              type="number"
              min={0}
              max={99999}
              value={seed}
              onChange={(e) => setSeed(Math.max(0, Number(e.target.value) || 0))}
              className="w-full rounded border border-lab-border bg-lab-elevated px-2.5 py-2 font-mono text-xs text-lab-text focus:border-lab-blue focus:outline-none"
            />
          </label>
        </div>
      </LabCard>

      {loading && <LoadingState message="Computing PCA distribution projections from DataStreamEngine..." />}
      {error && <ErrorState message={error} onRetry={() => void loadStream()} />}

      {!loading && !error && data && currentStage && initialStage && (
        <>
          {/* Timeline Playback Scrubber */}
          <LabCard>
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
              <button
                onClick={() => setPlaying((p) => !p)}
                className="inline-flex w-28 items-center justify-center gap-1.5 rounded-md bg-lab-blue px-3 py-2 text-xs font-medium text-white hover:bg-lab-blue/90"
              >
                {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                {playing ? "Pause" : "Playback"}
              </button>
              <div className="flex-1">
                <input
                  type="range"
                  min={0}
                  max={data.stages.length - 1}
                  value={stepIdx}
                  onChange={(e) => {
                    setPlaying(false);
                    setStepIdx(Number(e.target.value));
                  }}
                  className="w-full accent-lab-violet"
                />
                <div className="mt-1 flex justify-between font-mono text-[10px] text-lab-muted">
                  <span>Step 0</span>
                  <span>
                    Current: Step {currentStage.step} / {data.stages.length - 1}
                  </span>
                  <span>Shift transitions: {shiftSteps.length ? shiftSteps.join(", ") : "None"}</span>
                </div>
              </div>
              <StatusBadge
                label={currentStage.shift_occurred ? `SHIFT: ${currentStage.shift_type}` : currentStage.regime_type}
                tone={currentStage.shift_occurred ? "rose" : "blue"}
              />
            </div>
          </LabCard>

          <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
            <MetricTile label="Learning Stage" value={currentStage.regime_name} sublabel={`Domain ${currentStage.domain_id} · Concept ${currentStage.concept_id}`} tone="blue" />
            <MetricTile label="Centroid Drift (L2)" value={currentStage.centroid_shift_from_init.toFixed(2)} sublabel="Distance from initial reference centroid" tone={currentStage.centroid_shift_from_init > 1.0 ? "amber" : "emerald"} />
            <MetricTile label="Active Classes" value={currentStage.active_classes.join(", ")} sublabel={`Label noise rate: ${(currentStage.label_noise_rate * 100).toFixed(0)}%`} tone="violet" />
            <MetricTile
              label="PCA Variance Captured"
              value={`${(data.explained_variance_ratio.reduce((a, b) => a + b, 0) * 100).toFixed(1)}%`}
              sublabel={`PC1 ${(data.explained_variance_ratio[0] * 100).toFixed(1)}% · PC2 ${((data.explained_variance_ratio[1] ?? 0) * 100).toFixed(1)}%`}
            />
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <LabCard
              title="Current vs. Initial Distribution (2D PCA Projection)"
              subtitle="Muted slate markers show initial distribution (Step 0); colored markers show incoming batch by class"
            >
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 16, bottom: 10, left: 0 }}>
                    <CartesianGrid stroke="#1E2636" strokeDasharray="3 3" />
                    <XAxis type="number" dataKey="x" name="PC1" stroke="#6E788E" tick={{ fontSize: 11 }} />
                    <YAxis type="number" dataKey="y" name="PC2" stroke="#6E788E" tick={{ fontSize: 11 }} />
                    <ZAxis range={[36, 36]} />
                    <Tooltip
                      cursor={{ strokeDasharray: "3 3", stroke: "#4F86F7" }}
                      contentStyle={{ backgroundColor: "#11151E", borderColor: "#222A3A", fontSize: 11 }}
                    />
                    <Scatter name="Initial Reference (Step 0)" data={initialStage.points} fill="#475569" fillOpacity={0.35} />
                    {Array.from(new Set(currentStage.points.map((p) => p.label))).map((cls) => (
                      <Scatter
                        key={cls}
                        name={`Incoming Class ${cls}`}
                        data={currentStage.points.filter((p) => p.label === cls)}
                        fill={CLASS_COLORS[cls % CLASS_COLORS.length]}
                      />
                    ))}
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </LabCard>

            <LabCard
              title="Distribution Shift Trajectory Over Time"
              subtitle="Euclidean centroid drift from Step 0 and within-batch feature spread (vertical markers = true shifts)"
            >
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={data.stages} margin={{ top: 10, right: 16, bottom: 10, left: 0 }}>
                    <CartesianGrid stroke="#1E2636" strokeDasharray="3 3" />
                    <XAxis dataKey="step" stroke="#6E788E" tick={{ fontSize: 11 }} />
                    <YAxis stroke="#6E788E" tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#11151E", borderColor: "#222A3A", fontSize: 11 }}
                    />
                    {shiftSteps.map((s) => (
                      <ReferenceLine key={s} x={s} stroke="#E05A6D" strokeDasharray="3 3" strokeOpacity={0.7} />
                    ))}
                    <ReferenceLine x={currentStage.step} stroke="#8B7CF6" strokeWidth={1.5} />
                    <Line type="monotone" dataKey="centroid_shift_from_init" name="Centroid Shift" stroke="#4F86F7" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="feature_spread" name="Feature Spread" stroke="#2BB673" strokeWidth={1.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </LabCard>
          </div>
        </>
      )}
    </div>
  );
}
