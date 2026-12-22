"""Job construction, repetition-status summaries and shared readout/configuration selection for complete training dispatch. Metadata fixtures isolate job selection from actual expensive fits."""

from __future__ import annotations

import importlib.util
import json
import sys

from pathlib import Path
from types import SimpleNamespace
import pytest

pytest.importorskip('rbdl')


from motion_primitives.paths import PROJECT_ROOT as PRIMITIVES_ROOT

SCRIPT = PRIMITIVES_ROOT / "scripts/ExtractRiemannianFull.py"
SPEC = importlib.util.spec_from_file_location("extract_riemannian_full", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)

def test_build_jobs_uses_metadata_only(monkeypatch) -> None:
    monkeypatch.setattr(runner, "get_available_subjects", lambda **kwargs: ["sub-01"])
    monkeypatch.setattr(runner, "get_available_tasks", lambda *args, **kwargs: ["Cyl", "Pour"])
    monkeypatch.setattr(
        runner, "get_repetition_count",
        lambda subject, task, **kwargs: {"Cyl": 9, "Pour": 10}[task])

    jobs = runner.build_jobs("dataset", None, None)
    assert [(job.subject, job.task, job.expected_repetitions) for job in jobs] == [
        ("sub-01", "Cyl", 9),
        ("sub-01", "Pour", 10),
    ]


def test_job_summary_uses_repetition_statuses(tmp_path) -> None:
    job = runner.ExtractionJob("sub-01", "Cyl", 2)
    completed_dir = tmp_path / "sub-01/Cyl/rep-00"
    failed_dir = tmp_path / "sub-01/Cyl/rep-01"
    completed_dir.mkdir(parents=True)
    failed_dir.mkdir(parents=True)
    (completed_dir / "status.json").write_text(json.dumps({
        "status": "completed",
        "n_primitives": 4,
        "mean_endpoint_error": 2e-6,
        "runtime_seconds": 3.0,
    }))
    (failed_dir / "status.json").write_text(json.dumps({
        "status": "failed",
        "repetition": 1,
        "error": "failed",
    }))

    summary = runner.summarize_job(tmp_path, job)
    assert summary["completed_repetitions"] == 1
    assert summary["pending_repetitions"] == 1
    assert summary["failed_repetitions"][0]["repetition"] == 1

