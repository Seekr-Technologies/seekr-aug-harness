from __future__ import annotations

import pytest

from sf_aug_harness.state import (
    PipelineStateError,
    append_phase_run,
    content_hash,
    default_state_path,
    load_or_create_state,
    row_id_for,
    save_state,
    validate_state_source,
)


def test_state_create_save_load_and_validate(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    source.write_text('{"messages":[]}\n\n{"messages":[]}\n', encoding="utf-8")
    state_path = default_state_path(source)

    state = load_or_create_state(source, state_path)
    assert state["schema_version"] == 1
    assert state["source"]["path"] == str(source.resolve())
    assert state["source"]["fingerprint"].startswith("sha256:")
    assert state["source"]["row_count"] == 2
    assert state["rows"] == {}
    assert state["additions"] == []

    append_phase_run(
        state,
        phase="profile",
        started_at="2026-05-01T12:00:00-04:00",
        config={"sample_limit": 5},
        counts={"rows_seen": 2},
    )
    save_state(state_path, state)

    loaded = load_or_create_state(source, state_path)
    assert loaded["phase_runs"][0]["phase"] == "profile"
    assert loaded["phase_runs"][0]["counts"] == {"rows_seen": 2}


def test_state_rejects_source_fingerprint_mismatch(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    source.write_text('{"messages":[]}\n', encoding="utf-8")
    state_path = default_state_path(source)
    state = load_or_create_state(source, state_path)
    save_state(state_path, state)

    source.write_text('{"messages":[{"role":"user","content":"changed"}]}\n', encoding="utf-8")

    with pytest.raises(PipelineStateError, match="different input dataset"):
        load_or_create_state(source, state_path)


def test_row_id_is_stable_and_distinguishes_duplicate_lines() -> None:
    row = {"messages": [{"role": "user", "content": "same"}]}

    assert row_id_for(1, row) == row_id_for(1, {"messages": [{"content": "same", "role": "user"}]})
    assert row_id_for(1, row) != row_id_for(2, row)


def test_content_hash_uses_canonical_json() -> None:
    left = {"b": 2, "a": 1}
    right = {"a": 1, "b": 2}

    assert content_hash(left) == content_hash(right)


def test_validate_state_rejects_unsupported_row_id_strategy(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    state = load_or_create_state(source, default_state_path(source))
    state["source"]["row_id_strategy"] = "old"

    with pytest.raises(PipelineStateError, match="row_id_strategy"):
        validate_state_source(state, source)
