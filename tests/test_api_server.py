"""Integration and security validation tests for the ADAPTIVE-REASON FastAPI server."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from adaptive_reason.api.server import create_app


def test_health_overview_datasets_benchmarks_and_docs() -> None:
    client = TestClient(create_app())

    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["archived_raw_runs"] > 0

    r_ov = client.get("/api/v1/overview")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert "central_research_question" in ov
    assert len(ov["hypothesis_verdicts"]) == 4

    r_ds = client.get("/api/v1/datasets")
    assert r_ds.status_code == 200
    assert len(r_ds.json()["datasets"]) >= 6

    r_bench = client.get("/api/v1/benchmarks/comparison?suite=all")
    assert r_bench.status_code == 200
    b = r_bench.json()
    assert len(b["benchmarks"]) > 0
    assert len(b["conditions"]) > 0
    assert len(b["ablation"]) > 0

    r_stream = client.get("/api/v1/streams/preview?scenario=abrupt&dataset=synthetic_gaussian&seed=11")
    assert r_stream.status_code == 200
    sp = r_stream.json()
    assert len(sp["stages"]) == 36
    assert len(sp["stages"][0]["points"]) > 0

    r_docs = client.get("/api/v1/docs")
    assert r_docs.status_code == 200
    assert len(r_docs.json()["documents"]) >= 8

    r_doc = client.get("/api/v1/docs/problem_statement")
    assert r_doc.status_code == 200
    assert "ADAPTIVE-REASON" in r_doc.json()["content"]

    # Security: path traversal or unknown doc ID must be rejected
    assert client.get("/api/v1/docs/..%2F..%2Fpyproject.toml").status_code == 404
    assert client.get("/api/v1/docs/nonexistent_doc").status_code == 404


def test_experiment_input_validation_and_full_lifecycle() -> None:
    client = TestClient(create_app())

    # Security: unexpected extra field & invalid name characters must fail with 422
    bad_extra = client.post(
        "/api/v1/experiments",
        json={"name": "ok_name", "arbitrary_code": "__import__('os').system('echo hi')"},
    )
    assert bad_extra.status_code == 422

    bad_name = client.post(
        "/api/v1/experiments",
        json={"name": "bad; rm -rf /"},
    )
    assert bad_name.status_code == 422

    # Valid experiment submission
    create_resp = client.post(
        "/api/v1/experiments",
        json={
            "name": "pytest_live_run",
            "dataset": "synthetic_gaussian",
            "scenario": "abrupt",
            "architecture": "mlp",
            "controller_type": "rule_based",
            "learning_strategy": "der_pp",
            "memory_capacity": 120,
            "num_tasks": 3,
            "num_steps": 18,
            "batch_size": 24,
            "seed": 42,
        },
    )
    assert create_resp.status_code == 202
    job_id = create_resp.json()["job_id"]

    # Poll until completed
    status = "queued"
    for _ in range(60):
        st_resp = client.get(f"/api/v1/experiments/{job_id}/status")
        assert st_resp.status_code == 200
        status = st_resp.json()["status"]
        if status in {"completed", "failed"}:
            break
        time.sleep(0.1)

    assert status == "completed"

    res_resp = client.get(f"/api/v1/experiments/{job_id}/results")
    assert res_resp.status_code == 200
    res_data = res_resp.json()
    assert res_data["evaluation"]["anytime_average_accuracy"] > 0.0
    assert len(res_data["steps"]) == 18

    drift_resp = client.get(f"/api/v1/experiments/{job_id}/drift")
    assert drift_resp.status_code == 200
    assert len(drift_resp.json()["timeline"]) == 18

    adapt_resp = client.get(f"/api/v1/experiments/{job_id}/adaptation")
    assert adapt_resp.status_code == 200
    ad = adapt_resp.json()
    assert len(ad["decisions"]) == 18
    assert ad["decisions"][0]["justification"]
    assert "shift_type" in ad["decisions"][0]["inputs"]
