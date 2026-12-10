# ADAPTIVE-REASON: Installation & Environment Guide

This guide documents how to install both the Python continual learning research engine / FastAPI backend and the React + TypeScript interactive research frontend.

---

## 1. System Requirements

- **OS:** Windows 10/11, Linux (Ubuntu 22.04+), or macOS 13+.
- **Python:** 3.10 or 3.11+ (verified on Python `3.11.9`).
- **Node.js:** 20+ with `npm` 10+ (verified on `Node v24.19.0`, `npm 11.17.0`).
- **Hardware:** Runs fully on multi-core CPU (`torch` CPU wheel); NVIDIA CUDA GPU strongly recommended for planned full-epoch ResNet-18 Split CIFAR-100 / DomainNet-Mini extensions.

---

## 2. Backend & Research Engine Installation

```powershell
# Clone or enter repository root
cd "e:\Adaptive Reason"

# Create project-local virtual environment
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1

# Install pinned dependencies (or install via pyproject.toml)
pip install -r requirements.txt
pip install --no-deps -e .
```

*(Optional — CUDA Acceleration)*: If an NVIDIA GPU with CUDA 12.x is available and you wish to run GPU-accelerated vision benchmarks, install the matching CUDA PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) inside `.venv`. `adaptive_reason.utils.device.resolve_device("auto")` detects CUDA automatically and falls back cleanly to CPU otherwise.

### Verify Backend Installation
```powershell
.\.venv\Scripts\python -m pytest -v
```
All **41 unit and integration tests** (`39` core engine/drift/memory/controller/statistics tests + `2` FastAPI security & lifecycle tests) should pass.

---

## 3. Dataset Staging (Compact Official Benchmarks Only)

```powershell
.\.venv\Scripts\python scripts\prepare_datasets.py --datasets mnist cifar100
```
This downloads **MNIST** (~11 MB, CC BY-SA 3.0) and **CIFAR-100** (~169 MB, academic research / CC BY 4.0 mirrors) into `datasets/` and writes `datasets/dataset_manifest.json`. Synthetic streams (`synthetic_gaussian`, `sea`, `rotating_hyperplane`) require zero downloads. Full **DomainNet** (~18 GB) is intentionally excluded from automated CPU staging.

---

## 4. Interactive Research Platform Installation (Frontend)

```powershell
npm --prefix frontend install
npm --prefix frontend run build
```

---

## 5. Starting the Platform

Open two terminals at the repository root:

```powershell
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000 | OpenAPI: /docs)
.\.venv\Scripts\python scripts\run_api.py --host 127.0.0.1 --port 8000

# Terminal 2 — React Research Laboratory UI (http://localhost:5173)
npm --prefix frontend run dev
```

Navigate to **`http://localhost:5173`** in your browser.
