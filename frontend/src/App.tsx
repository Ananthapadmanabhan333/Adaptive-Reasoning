import React, { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  BarChart3,
  BookOpen,
  BrainCircuit,
  Compass,
  FlaskConical,
  Menu,
  Radio,
  TrendingDown,
  X,
} from "lucide-react";
import { api } from "./api/client";
import { BenchmarkComparisonPanel } from "./components/panels/BenchmarkComparisonPanel";
import { ControllerPanel } from "./components/panels/ControllerPanel";
import { DocsPanel } from "./components/panels/DocsPanel";
import { DriftMonitorPanel } from "./components/panels/DriftMonitorPanel";
import { ExperimentLabPanel } from "./components/panels/ExperimentLabPanel";
import { ForgettingPanel } from "./components/panels/ForgettingPanel";
import { OverviewPanel } from "./components/panels/OverviewPanel";
import { StreamLabPanel } from "./components/panels/StreamLabPanel";
import type {
  DatasetInfo,
  ExperimentStatusResponse,
  HealthResponse,
  OverviewResponse,
} from "./types/api";

const NAV_ITEMS = [
  { id: "overview", label: "Research Overview", icon: Compass },
  { id: "stream", label: "Live Stream Lab", icon: Radio },
  { id: "drift", label: "Shift Monitor", icon: Activity },
  { id: "controller", label: "Adaptive Controller", icon: BrainCircuit },
  { id: "lab", label: "Experiment Lab", icon: FlaskConical },
  { id: "forgetting", label: "Forgetting Analysis", icon: TrendingDown },
  { id: "benchmarks", label: "Benchmarks & Stats", icon: BarChart3 },
  { id: "docs", label: "Documentation", icon: BookOpen },
] as const;

export default function App() {
  const [activeTab, setActiveTab] = useState<string>("overview");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [jobs, setJobs] = useState<ExperimentStatusResponse[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [loadingInit, setLoadingInit] = useState(true);
  const [initError, setInitError] = useState<string | null>(null);

  const loadInitial = async () => {
    setLoadingInit(true);
    setInitError(null);
    try {
      const [h, ov, ds, exps] = await Promise.all([
        api.getHealth(),
        api.getOverview(),
        api.getDatasets(),
        api.listExperiments(),
      ]);
      setHealth(h);
      setOverview(ov);
      setDatasets(ds.datasets);
      setJobs(exps);
      if (exps.length > 0 && !selectedJobId) {
        setSelectedJobId(exps[0].job_id);
      }
    } catch (err) {
      setInitError(
        err instanceof Error
          ? `${err.message}. Ensure the FastAPI backend is running on http://127.0.0.1:8000.`
          : "Unable to connect to ADAPTIVE-REASON backend."
      );
    } finally {
      setLoadingInit(false);
    }
  };

  const refreshJobs = async () => {
    try {
      const [h, exps] = await Promise.all([api.getHealth(), api.listExperiments()]);
      setHealth(h);
      setJobs(exps);
    } catch {
      // Non-fatal background refresh
    }
  };

  useEffect(() => {
    void loadInitial();
  }, []);

  const handleJobCreated = (job: ExperimentStatusResponse) => {
    setJobs((prev) => [job, ...prev]);
    setSelectedJobId(job.job_id);
  };

  const navigate = (tab: string) => {
    setActiveTab(tab);
    setMobileMenuOpen(false);
  };

  return (
    <div className="flex min-h-screen bg-lab-bg text-lab-text">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-lab-border bg-lab-surface lg:flex">
        <div className="border-b border-lab-border px-5 py-5">
          <div className="font-mono text-[10px] font-semibold uppercase tracking-[0.18em] text-lab-blue">
            Continual Learning Lab
          </div>
          <div className="mt-1 text-base font-semibold tracking-tight text-lab-text">
            ADAPTIVE-REASON
          </div>
          <div className="mt-0.5 font-mono text-[11px] text-lab-subtle">
            v{health?.version ?? "0.2.0"} · B-NSCL Platform
          </div>
        </div>

        <nav className="flex-1 space-y-1 px-3 py-4">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => navigate(item.id)}
                className={`flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-left text-xs font-medium transition ${
                  active
                    ? "border border-lab-blue/30 bg-lab-blue/10 text-lab-text"
                    : "border border-transparent text-lab-muted hover:bg-lab-elevated/60 hover:text-lab-text"
                }`}
              >
                <Icon className={`h-4 w-4 ${active ? "text-lab-blue" : "text-lab-subtle"}`} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-lab-border px-4 py-3.5 font-mono text-[11px]">
          <div className="flex items-center justify-between">
            <span className="text-lab-muted">Backend</span>
            <span className={health ? "text-lab-emerald" : "text-lab-rose"}>
              {health ? "CONNECTED" : "OFFLINE"}
            </span>
          </div>
          <div className="mt-1 flex items-center justify-between text-[10px] text-lab-subtle">
            <span>Archived Runs</span>
            <span>{health?.archived_raw_runs ?? "—"}</span>
          </div>
        </div>
      </aside>

      {/* Mobile Header + Drawer */}
      <div className="flex flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-lab-border bg-lab-surface px-4 py-3 lg:hidden">
          <div>
            <div className="text-sm font-semibold tracking-tight text-lab-text">ADAPTIVE-REASON</div>
            <div className="font-mono text-[10px] text-lab-muted">Continual Learning Laboratory</div>
          </div>
          <button
            onClick={() => setMobileMenuOpen((v) => !v)}
            className="rounded border border-lab-border bg-lab-elevated p-1.5 text-lab-text"
            aria-label="Toggle navigation"
          >
            {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </header>

        {mobileMenuOpen && (
          <div className="border-b border-lab-border bg-lab-surface px-3 py-2 lg:hidden">
            <div className="grid grid-cols-2 gap-1.5">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => navigate(item.id)}
                    className={`flex items-center gap-2 rounded px-2.5 py-2 text-xs ${
                      active ? "bg-lab-blue/15 text-lab-text" : "text-lab-muted"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    <span className="truncate">{item.label}</span>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Main Workspace */}
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <AnimatePresence mode="wait">
            <motion.div
              key={activeTab}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.16, ease: "easeOut" }}
            >
              {activeTab === "overview" && (
                <OverviewPanel
                  overview={overview}
                  health={health}
                  datasets={datasets}
                  loading={loadingInit}
                  error={initError}
                  onRetry={() => void loadInitial()}
                  onNavigate={navigate}
                />
              )}
              {activeTab === "stream" && <StreamLabPanel />}
              {activeTab === "drift" && (
                <DriftMonitorPanel
                  jobs={jobs}
                  selectedJobId={selectedJobId}
                  onSelectJob={setSelectedJobId}
                  onNavigate={navigate}
                />
              )}
              {activeTab === "controller" && (
                <ControllerPanel
                  jobs={jobs}
                  selectedJobId={selectedJobId}
                  onSelectJob={setSelectedJobId}
                  onNavigate={navigate}
                />
              )}
              {activeTab === "lab" && (
                <ExperimentLabPanel
                  datasets={datasets}
                  jobs={jobs}
                  activeJobId={selectedJobId}
                  onJobCreated={handleJobCreated}
                  onSelectJob={setSelectedJobId}
                  onRefreshJobs={refreshJobs}
                  onNavigate={navigate}
                />
              )}
              {activeTab === "forgetting" && (
                <ForgettingPanel
                  jobs={jobs}
                  selectedJobId={selectedJobId}
                  onSelectJob={setSelectedJobId}
                  onNavigate={navigate}
                />
              )}
              {activeTab === "benchmarks" && <BenchmarkComparisonPanel />}
              {activeTab === "docs" && <DocsPanel />}
            </motion.div>
          </AnimatePresence>
        </main>
      </div>
    </div>
  );
}
