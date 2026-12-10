import type {
  AdaptationResponse,
  BenchmarkComparisonResponse,
  DatasetInfo,
  DocContent,
  DocMeta,
  DriftMonitorResponse,
  ExperimentCreateRequest,
  ExperimentResultsResponse,
  ExperimentStatusResponse,
  HealthResponse,
  OverviewResponse,
  StreamPreviewResponse,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") {
        detail = body.detail;
      } else if (Array.isArray(body?.detail)) {
        detail = body.detail.map((d: { msg?: string; loc?: string[] }) => `${d.loc?.join(".")}: ${d.msg}`).join("; ");
      }
    } catch {
      // Ignore non-JSON error bodies
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  getHealth: () => request<HealthResponse>("/api/v1/health"),
  getOverview: () => request<OverviewResponse>("/api/v1/overview"),
  getDatasets: () => request<{ datasets: DatasetInfo[]; manifest: Record<string, unknown> }>("/api/v1/datasets"),
  getBenchmarks: (suite = "all") =>
    request<BenchmarkComparisonResponse>(`/api/v1/benchmarks/comparison?suite=${encodeURIComponent(suite)}`),
  previewStream: (params: { scenario: string; dataset: string; seed: number; shift_intensity: number }) => {
    const qs = new URLSearchParams({
      scenario: params.scenario,
      dataset: params.dataset,
      seed: String(params.seed),
      shift_intensity: String(params.shift_intensity),
    });
    return request<StreamPreviewResponse>(`/api/v1/streams/preview?${qs.toString()}`);
  },
  listExperiments: () => request<ExperimentStatusResponse[]>("/api/v1/experiments"),
  createExperiment: (payload: ExperimentCreateRequest) =>
    request<ExperimentStatusResponse>("/api/v1/experiments", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getExperimentStatus: (jobId: string) =>
    request<ExperimentStatusResponse>(`/api/v1/experiments/${encodeURIComponent(jobId)}/status`),
  getExperimentResults: (jobId: string) =>
    request<ExperimentResultsResponse>(`/api/v1/experiments/${encodeURIComponent(jobId)}/results`),
  getExperimentDrift: (jobId: string) =>
    request<DriftMonitorResponse>(`/api/v1/experiments/${encodeURIComponent(jobId)}/drift`),
  getExperimentAdaptation: (jobId: string) =>
    request<AdaptationResponse>(`/api/v1/experiments/${encodeURIComponent(jobId)}/adaptation`),
  listArchivedRuns: (suite = "benchmarks") =>
    request<{ suite: string; runs: string[] }>(`/api/v1/archived-runs?suite=${encodeURIComponent(suite)}&limit=80`),
  getArchivedRun: (suite: string, runId: string) =>
    request<{
      run_id: string;
      suite: string;
      summary: Record<string, unknown>;
      steps: Record<string, unknown>[];
      decisions: { step: number; strategy: string; justification: string }[];
    }>(`/api/v1/archived-runs/${encodeURIComponent(suite)}/${encodeURIComponent(runId)}`),
  listDocs: () => request<{ documents: DocMeta[] }>("/api/v1/docs"),
  readDoc: (docId: string) => request<DocContent>(`/api/v1/docs/${encodeURIComponent(docId)}`),
};
