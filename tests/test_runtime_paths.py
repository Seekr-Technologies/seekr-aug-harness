from __future__ import annotations

import argparse
import json
from pathlib import Path

from sf_aug_harness.engine import finetune, monitor
from sf_aug_harness.engine.runtime_paths import cache_dir, debug_dir, jobs_dir, state_dir


def _sidecar_args(sidecar_dir: Path | None = None) -> argparse.Namespace:
    return argparse.Namespace(
        dataset=[],
        training_files=["train.jsonl"],
        project="Project",
        project_id="proj-1",
        base_model="model",
        fine_tuning_mode="lora",
        n_epochs=1,
        n_checkpoints=1,
        batch_size=1,
        learning_rate=2e-5,
        max_length=2048,
        gradient_checkpointing=True,
        lora_r=8,
        lora_alpha=16,
        n_accelerators=1,
        accel_type="MI300X",
        sidecar_dir=sidecar_dir,
    )


def test_runtime_paths_default_to_local_state_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert state_dir() == Path(".sf-aug-harness")
    assert jobs_dir() == Path(".sf-aug-harness/jobs")
    assert cache_dir() == Path(".sf-aug-harness/cache")
    assert debug_dir() == Path(".sf-aug-harness/debug")


def test_runtime_paths_can_be_overridden(tmp_path, monkeypatch) -> None:
    state = tmp_path / "state"
    monkeypatch.setenv("SFAUG_HARNESS_STATE_DIR", str(state))
    assert state_dir() == state
    assert jobs_dir() == state / "jobs"


def test_finetune_sidecar_defaults_to_jobs_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = finetune.write_sidecar("ft-123", "cmd", _sidecar_args())
    assert path == Path(".sf-aug-harness/jobs/ft-123.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["job_id"] == "ft-123"
    assert payload["training_files"] == ["train.jsonl"]


def test_finetune_and_monitor_share_job_ids_path(tmp_path) -> None:
    sidecar_dir = tmp_path / "jobs"
    saved = finetune.save_ft_ids([{"ft_id": "ft-123", "dataset": "train.jsonl"}], sidecar_dir)
    assert saved == sidecar_dir / "ft_job_ids.json"
    args = argparse.Namespace(ft_ids=None, sidecar_dir=sidecar_dir)
    assert monitor.resolve_ft_ids(args) == ["ft-123"]
