# ADAPTIVE-REASON: REST API Reference & Security Model

**Base URL (Local Development):** `http://127.0.0.1:8000`  
**Interactive OpenAPI / Swagger UI:** `http://127.0.0.1:8000/docs`  
**Implementation:** [`src/adaptive_reason/api/server.py`](file:///e:/Adaptive%20Reason/src/adaptive_reason/api/server.py), [`schemas.py`](file:///e:/Adaptive%20Reason/src/adaptive_reason/api/schemas.py), [`job_manager.py`](file:///e:/Adaptive%20Reason/src/adaptive_reason/api/job_manager.py)

---

## 1. Security & Validation Guarantees

1. **Zero Arbitrary Code Execution:** Every experiment parameter is validated via Pydantic v2 (`ConfigDict(extra="forbid")`) against explicit `Literal` allowlists (`dataset`, `scenario`, `architecture`, `controller_type`, `learning_strategy`, `memory_selection`) and strict numeric bounds (`num_steps ∈ [12, 100]`, `batch_size ∈ [16, 64]`, `memory_capacity ∈ [0, 2000]`, `seed ∈ [0, 100000]`). Unexpected fields or disallowed characters in `name` return `422 Unprocessable Entity`.
2. **Path-Traversal Protection:** Documentation endpoints (`/api/v1/docs/{doc_id}`) resolve strictly against an immutable server-side allowlist (`DOC_CATALOG`), and archived run lookups reject `..`, `/`, and `\` path components.
3. **Bounded Compute Concurrency:** Background PyTorch experiments execute inside a fixed-size `ThreadPoolExecutor(max_workers=2)` to prevent resource exhaustion.
4. **Scoped CORS:** Restricted to localhost frontend origins (`localhost:5173`, `127.0.0.1:5173`, `localhost:4173`, `localhost:3000`) with `GET`/`POST` methods only.

---

## 2. Endpoint Reference

| Method | Path | Purpose | Status Codes |
| :---: | :--- | :--- | :---: |
| `GET` | `/api/v1/health` | System health, PyTorch version, CUDA/CPU device, CPU cores, archived run count, staged datasets, active/completed live jobs | `200` |
| `GET` | `/api/v1/overview` | Central research question, objectives, 5-stage causal architecture, key verified multi-seed metrics, and honest H1–H4 verdicts | `200` |
| `GET` | `/api/v1/datasets` | Verified dataset inventory (`synthetic_gaussian`, `sea`, `rotating_hyperplane`, `rotated_mnist`, `permuted_mnist`, `split_cifar100`, `domainnet_mini`) with licenses, staging status, and limitations | `200` |
| `GET` | `/api/v1/streams/preview` | Real 2D PCA projection of incoming vs. initial distributions across stream stages (`scenario`, `dataset`, `seed`, `shift_intensity`) | `200`, `422` |
| `GET` | `/api/v1/benchmarks/comparison` | Real multi-seed processed tables (`suite=all\|benchmarks\|conditions\|memory_sweep\|compute_sweep\|ablation\|decision_freq`) including Holm–Bonferroni significance audits | `200`, `422` |
| `GET` | `/api/v1/archived-runs` | Lists archived raw runs under `results/raw/{suite}` (`suite=benchmarks\|conditions\|ablation`, `limit`) | `200` |
| `GET` | `/api/v1/archived-runs/{suite}/{run_id}` | Loads exact raw `summary.json`, `steps.csv`, and `decisions.json` for a single archived laboratory run | `200`, `404` |
| `POST` | `/api/v1/experiments` | Validates `ExperimentCreateRequest` and queues a real PyTorch continual learning experiment in the background | `202`, `400`, `422` |
| `GET` | `/api/v1/experiments` | Lists all interactive experiments created during the current server session | `200` |
| `GET` | `/api/v1/experiments/{job_id}/status` | Live job status (`queued`, `running`, `completed`, `failed`), current step, progress percentage, elapsed time, and latest step telemetry | `200`, `404` |
| `GET` | `/api/v1/experiments/{job_id}/results` | Full `EvaluationSummary`, step-by-step learning & per-task probe forgetting curves, and FLOP/latency resource timeline | `200`, `404` |
| `GET` | `/api/v1/experiments/{job_id}/drift` | Multi-detector shift monitoring timeline (BBSD KS+MMD, Label JS + Novel Classes, Page-Hinkley, River ADWIN, Entropy Z-score), alert log, and diagnostic explanations | `200`, `404` |
| `GET` | `/api/v1/experiments/{job_id}/adaptation` | Adaptive controller strategy counts, memory & charged FLOP breakdown, and per-step causal inputs + natural-language justifications | `200`, `404` |
| `GET` | `/api/v1/docs` | Lists all allowlisted research and experimental markdown documents | `200` |
| `GET` | `/api/v1/docs/{doc_id}` | Returns full verified markdown content for a single allowlisted document | `200`, `404` |

---

## 3. Example API Calls (PowerShell / curl)

### Check Health
```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/health
```

### Launch a Validated Experiment
```powershell
$body = @{
  name               = "demo_composite_dt"
  dataset            = "synthetic_gaussian"
  scenario           = "composite"
  architecture       = "mlp"
  controller_type    = "rule_based"
  learning_strategy  = "der_pp"
  memory_capacity    = 300
  memory_selection   = "class_balanced"
  num_tasks          = 3
  num_steps          = 48
  batch_size         = 32
  shift_intensity    = 1.6
  label_noise_rate   = 0.0
  decision_frequency = 2
  seed               = 42
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/experiments -ContentType "application/json" -Body $body
```

### Poll Status & Retrieve Controller Decisions
```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/experiments/<job_id>/status
Invoke-RestMethod http://127.0.0.1:8000/api/v1/experiments/<job_id>/adaptation
```
