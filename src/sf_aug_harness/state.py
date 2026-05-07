from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
ROW_ID_STRATEGY = "line-index+sha256-canonical-row-v1"


class PipelineStateError(RuntimeError):
    """User-facing pipeline state validation error."""


@dataclass(frozen=True)
class SourceMetadata:
    path: str
    fingerprint: str
    size_bytes: int
    row_count: int
    row_id_strategy: str = ROW_ID_STRATEGY


def utc_now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def default_state_path(source_path: Path) -> Path:
    return source_path.with_suffix(".pipeline.json")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def row_id_for(line_number: int, row: Any) -> str:
    digest = hashlib.sha256(canonical_json(row).encode("utf-8")).hexdigest()[:12]
    return f"row_{line_number:06d}_{digest}"


def row_id_for_raw(line_number: int, raw: str) -> str:
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"row_{line_number:06d}_{digest}"


def raw_content_hash(raw: str) -> str:
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def count_nonempty_lines(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def source_metadata(source_path: Path) -> SourceMetadata:
    source_path = source_path.resolve()
    if not source_path.exists():
        raise PipelineStateError(f"source file not found: {source_path}")
    return SourceMetadata(
        path=str(source_path),
        fingerprint=file_fingerprint(source_path),
        size_bytes=source_path.stat().st_size,
        row_count=count_nonempty_lines(source_path),
    )


def new_state(source_path: Path) -> dict[str, Any]:
    now = utc_now_iso()
    source = source_metadata(source_path)
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": now,
        "updated_at": now,
        "source": {
            "path": source.path,
            "fingerprint": source.fingerprint,
            "size_bytes": source.size_bytes,
            "row_count": source.row_count,
            "row_id_strategy": source.row_id_strategy,
        },
        "phase_runs": [],
        "profile": {},
        "rows": {},
        "additions": [],
        "exports": [],
    }


def load_state(path: Path) -> dict[str, Any]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PipelineStateError(f"invalid pipeline state JSON: {path}: {exc.msg}") from exc
    if not isinstance(state, dict):
        raise PipelineStateError(f"pipeline state must be a JSON object: {path}")
    if state.get("schema_version") != SCHEMA_VERSION:
        raise PipelineStateError(
            f"unsupported pipeline state schema_version: {state.get('schema_version')!r}"
        )
    return state


def validate_state_source(state: dict[str, Any], source_path: Path) -> SourceMetadata:
    current = source_metadata(source_path)
    state_source = state.get("source")
    if not isinstance(state_source, dict):
        raise PipelineStateError("pipeline state is missing source metadata")
    state_fingerprint = state_source.get("fingerprint")
    if state_fingerprint != current.fingerprint:
        raise PipelineStateError(
            "pipeline state was created for a different input dataset "
            f"(state={state_fingerprint}, current={current.fingerprint})"
        )
    if state_source.get("row_id_strategy") != ROW_ID_STRATEGY:
        raise PipelineStateError(
            "pipeline state uses unsupported row_id_strategy: "
            f"{state_source.get('row_id_strategy')!r}"
        )
    return current


def load_or_create_state(source_path: Path, state_path: Path) -> dict[str, Any]:
    if state_path.exists():
        state = load_state(state_path)
        validate_state_source(state, source_path)
        return state
    return new_state(source_path)


def save_state(path: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = utc_now_iso()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def append_phase_run(
    state: dict[str, Any],
    *,
    phase: str,
    started_at: str,
    config: dict[str, Any],
    counts: dict[str, Any],
) -> None:
    phase_runs = state.setdefault("phase_runs", [])
    if not isinstance(phase_runs, list):
        raise PipelineStateError("pipeline state phase_runs must be a list")
    phase_runs.append(
        {
            "phase": phase,
            "started_at": started_at,
            "finished_at": utc_now_iso(),
            "config": config,
            "counts": counts,
        }
    )
