export interface HealthResponse {
  status: "ok";
  version: string;
  device: string;
  cuda_available: boolean;
  torch_version: string;
  cpu_count: number | null;
  archived_raw_runs: number;
  active_jobs: number;
  completed_jobs: number;
  staged_datasets: string[];
}

export interface OverviewResponse {
  project_title: string;
  subtitle: string;
  central_research_question: string;
  objectives: string[];
  architecture_stages: { stage: string; detail: string }[];
  experiment_status: {
    archived_raw_runs: number;
    completed_benchmark_suites: number;
    active_live_jobs: number;
    completed_live_jobs: number;
    hardware_environment: Record<string, unknown>;
  };
  key_verified_metrics: {
    stationary_flop_reduction_vs_der_pct: number | null;
    tight_budget_120m_adaptive_anytime_acc: number | null;
    tight_budget_120m_der_anytime_acc: number | null;
    permuted_mnist_adaptive_retention: number | null;
    composite_adaptive_anytime_acc: number | null;
    composite_adaptive_flops_m: number | null;
  };
  hypothesis_verdicts: {
    id: string;
    title: string;
    verdict: string;
    summary: string;
  }[];
}

export interface DatasetInfo {
  id: string;
  name: string;
  modality: string;
  scenarios: string[];
  license: string;
  staged: boolean;
  status: string;
  limitations: string;
}

export interface ExperimentCreateRequest {
  name: string;
  dataset: "synthetic_gaussian" | "sea" | "rotating_hyperplane" | "rotated_mnist" | "permuted_mnist" | "split_cifar100";
  scenario: "stationary" | "abrupt" | "gradual" | "recurring" | "class_il" | "domain_il" | "task_il" | "composite";
  architecture: "mlp" | "cnn";
  controller_type: "rule_based" | "bandit" | "fixed" | "periodic";
  learning_strategy:
    | "naive_finetune"
    | "experience_replay"
    | "ewc"
    | "lwf"
    | "der_pp"
    | "agem"
    | "tta_tent"
    | "buffer_realignment";
  memory_capacity: number;
  memory_selection: "reservoir" | "class_balanced" | "ring" | "importance_weighted";
  num_tasks: number;
  num_steps: number;
  batch_size: number;
  shift_intensity: number;
  label_noise_rate: number;
  decision_frequency: number;
  max_total_flops: number | null;
  seed: number;
}

export interface ExperimentStatusResponse {
  job_id: string;
  name: string;
  status: "queued" | "running" | "completed" | "failed";
  created_utc: string;
  started_utc: string | null;
  completed_utc: string | null;
  elapsed_s: number;
  current_step: number;
  total_steps: number;
  progress_pct: number;
  config_summary: Record<string, unknown>;
  latest_telemetry: Record<string, unknown> | null;
  error: string | null;
}

export interface StepRecord {
  step: number;
  regime_name: string;
  regime_type: string;
  prequential_accuracy: number;
  ece: number;
  brier_score: number;
  shift_ground_truth: boolean;
  shift_detected: boolean;
  estimated_shift_type: string;
  selected_strategy: string;
  num_gradient_steps: number;
  probe_accuracies?: Record<string, number>;
  first_task_probe_accuracy?: number | null;
  mean_probe_accuracy?: number | null;
}

export interface EvaluationSummary {
  final_prequential_accuracy: number;
  anytime_average_accuracy: number;
  final_average_retention_accuracy: number;
  previous_task_retention: number;
  obsolete_concept_accuracy: number | null;
  forgetting_measure: number;
  backward_transfer: number;
  forward_transfer: number | null;
  worst_regime_accuracy: number;
  mean_detection_delay: number | null;
  mean_adaptation_delay: number | null;
  mean_recovery_time: number | null;
  mean_pre_shift_accuracy: number | null;
  mean_post_shift_accuracy: number | null;
  false_alarm_rate: number;
  mean_ece: number;
  mean_brier_score: number;
  total_train_time_s: number;
  mean_inference_latency_ms: number;
  total_flops: number;
  controller_overhead_ratio: number;
  peak_memory_mb: number;
  number_of_model_updates: number;
  strategy_counts: Record<string, number>;
  per_regime_accuracy: Record<string, number>;
  final_probe_accuracies: Record<string, number>;
}

export interface ExperimentResultsResponse {
  job_id: string;
  status: string;
  name?: string;
  device?: string;
  progress_pct?: number;
  evaluation: EvaluationSummary | null;
  steps?: StepRecord[];
  live_steps?: Record<string, unknown>[];
  resource_timeline?: {
    step: number;
    inference_latency_ms: number;
    train_time_ms: number;
    model_flops: number;
    controller_flops: number;
    memory_mb: number;
  }[];
  error?: string | null;
}

export interface DriftTimelinePoint {
  step: number;
  detected: boolean;
  estimated_shift_type: string;
  confidence: number;
  severity: number;
  novel_classes: number[];
  diagnostic_note: string;
  prediction_error: number | null;
  calibrated_confidence: number | null;
  predictive_entropy: number | null;
  detectors: Record<
    string,
    {
      detected: boolean;
      confidence: number;
      severity: number;
      shift_type: string;
      details: Record<string, unknown>;
    }
  >;
}

export interface DriftMonitorResponse {
  job_id: string;
  status: string;
  current_status: string;
  total_alerts?: number;
  false_alarm_rate?: number;
  mean_detection_delay?: number | null;
  timeline: DriftTimelinePoint[];
  alerts: DriftTimelinePoint[];
}

export interface AdaptationDecisionItem {
  step: number;
  strategy_name: string;
  controller_type: string;
  overrides: Record<string, unknown>;
  justification: string;
  inputs: {
    shift_detected?: boolean;
    shift_type?: string;
    shift_severity?: number;
    recent_accuracy?: number;
    predictive_entropy?: number;
    epistemic_uncertainty?: number;
    calibrated_confidence?: number;
    retention_probe_accuracy?: number | null;
    retention_drop?: number;
    memory_samples?: number;
    memory_utilization?: number;
    remaining_flops_ratio?: number | null;
  };
  step_model_flops: number;
  step_controller_flops: number;
}

export interface AdaptationResponse {
  job_id: string;
  status: string;
  controller_type: string;
  current_strategy: string | null;
  available_strategies: string[];
  strategy_counts?: Record<string, number>;
  memory_budget_capacity?: number;
  peak_memory_mb?: number;
  total_model_flops?: number;
  total_controller_flops?: number;
  controller_overhead_ratio?: number;
  decisions: AdaptationDecisionItem[];
}

export interface StreamPreviewStage {
  step: number;
  regime_name: string;
  regime_type: string;
  domain_id: number;
  concept_id: number;
  shift_occurred: boolean;
  shift_type: string;
  shift_intensity: number;
  active_classes: number[];
  label_noise_rate: number;
  centroid_x: number;
  centroid_y: number;
  centroid_shift_from_init: number;
  feature_spread: number;
  points: { x: number; y: number; label: number }[];
}

export interface StreamPreviewResponse {
  dataset: string;
  scenario: string;
  seed: number;
  explained_variance_ratio: number[];
  stages: StreamPreviewStage[];
}

export interface BenchmarkComparisonResponse {
  benchmarks?: Record<string, unknown>[];
  benchmarks_significance?: Record<string, unknown>[];
  conditions?: Record<string, unknown>[];
  conditions_significance?: Record<string, unknown>[];
  memory_sweep?: Record<string, unknown>[];
  compute_sweep?: Record<string, unknown>[];
  ablation?: Record<string, unknown>[];
  ablation_significance?: Record<string, unknown>[];
  decision_freq?: Record<string, unknown>[];
}

export interface DocMeta {
  id: string;
  title: string;
  category: string;
}

export interface DocContent extends DocMeta {
  content: string;
}
