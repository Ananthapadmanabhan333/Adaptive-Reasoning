# ADAPTIVE-REASON: Interactive Research Platform Guide

This guide covers installing, running, and navigating the full-stack **ADAPTIVE-REASON Interactive Research Platform** (FastAPI backend + React/TypeScript/Tailwind/Recharts/Framer Motion frontend).

---

## 1. Prerequisites

- **Python 3.11+** with the project virtual environment (`.venv`) configured per [`requirements.txt`](file:///e:/Adaptive%20Reason/requirements.txt) (includes `fastapi`, `uvicorn`, `httpx`, `torch`, `river`, `scikit-learn`, `scipy`, `pandas`, `pydantic`).
- **Node.js 20+** and **npm 10+** (verified with `Node v24.19.0`, `npm 11.17.0`).

---

## 2. Installation

### Backend (Python)
```powershell
# From repository root: e:\Adaptive Reason
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1

# Verify core + API tests
.\.venv\Scripts\python -m pytest -v
```

### Frontend (React + TypeScript + Tailwind + Recharts)
```powershell
cd frontend
npm install
npm run build   # Optional production bundle verification
cd ..
```

---

## 3. Startup Commands

Open **two terminals** at the repository root (`e:\Adaptive Reason`):

### Terminal 1 — FastAPI Research Backend (`http://127.0.0.1:8000`)
```powershell
.\.venv\Scripts\python scripts\run_api.py --host 127.0.0.1 --port 8000
```

### Terminal 2 — React Research Laboratory Frontend (`http://localhost:5173`)
```powershell
npm --prefix frontend run dev
```

Open **`http://localhost:5173`** in your browser. Vite automatically proxies `/api/*` requests to `http://127.0.0.1:8000`.

*(For production static preview after `npm --prefix frontend run build`, run `npm --prefix frontend run preview` on port `4173` while keeping the FastAPI backend running on port `8000`.)*

---

## 4. Platform Modules

1. **Research Overview:** Central research question, objectives, 5-stage causal continual learning architecture, verified multi-seed KPIs, honest H1–H4 verdicts, live hardware telemetry, and dataset provenance/license table.
2. **Live Stream Lab:** Interactive scenario & generator switcher with playback scrubber visualizing real 2D PCA projections of incoming batches vs. initial Step-0 reference distributions, centroid drift, and shift transitions.
3. **Distribution Shift Monitor:** Synchronized error-rate, calibrated confidence, predictive entropy, and shift-severity timeline with clickable alert cards displaying per-detector evidence (BBSD KS+MMD, Label JS + Novel Classes, Page-Hinkley, River ADWIN, Entropy Z-score) and diagnostic explanations.
4. **Adaptive Controller:** Strategy portfolio utilization chart, memory & charged FLOP breakdown (`model_flops` vs. `controller_flops`), and a step-by-step **Decision Inspector** revealing exact causal inputs and logged justifications.
5. **Experiment Lab:** Strictly validated configuration workbench launching real PyTorch jobs in background workers with live progress polling and step-by-step prequential accuracy curves.
6. **Forgetting Analysis:** Online learning curves, per-task held-out probe retention/forgetting trajectories, Backward Transfer ($BWT$), Previous-Task Retention, and final per-probe accuracy bars for both live session jobs and all **838 archived multi-seed runs**.
7. **Benchmarks & Stats:** Interactive exploration of real processed multi-seed tables across Core Benchmarks, 8 Controlled Conditions, Compute Pareto Sweep, Memory Capacity Sweep, Controlled Ablations, and Controller Decision Frequency ($k \in \{1, 2, 5, 10\}$).
8. **Documentation:** Built-in reader serving all 12 verified Markdown research and experimental documents directly from `docs/`.
