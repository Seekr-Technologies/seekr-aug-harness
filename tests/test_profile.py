from __future__ import annotations

import json

import pytest

from sf_aug_harness.cli import main as cli_main
from sf_aug_harness.profile import build_profile, run_profile


def _row(question: str, answer: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


def _write_jsonl(path, rows: list[str | dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            if isinstance(row, str):
                f.write(row + "\n")
            else:
                f.write(json.dumps(row) + "\n")


def test_build_profile_summarizes_without_row_decisions(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    duplicate = _row("same question", "This answer is long enough to be a duplicate.")
    _write_jsonl(
        source,
        [
            "{bad json",
            {"messages": [{"role": "user", "content": "bad shape"}]},
            _row("empty", ""),
            _row("short", "40-038"),
            _row("vague", "This is not specified in the provided material."),
            duplicate,
            duplicate,
        ],
    )

    profile = build_profile(source, min_answer_chars=25, sample_limit=3)

    assert profile["counts"] == {
        "rows_seen": 7,
        "malformed_json": 1,
        "valid_json": 6,
        "single_turn_system_user_assistant": 5,
        "not_single_turn_system_user_assistant": 1,
        "empty_answer": 1,
        "short_answer_candidates": 2,
        "vague_phrase_candidates": 1,
        "exact_duplicate_groups": 1,
        "exact_duplicate_rows": 1,
    }
    assert profile["answer_length"]["count"] == 5
    assert profile["answer_length"]["min"] == 0
    assert profile["answer_length"]["buckets"]["empty"] == 1
    assert profile["samples"]["short_answer_candidates"][0]["answer"] == ""
    assert profile["samples"]["vague_phrase_candidates"][0]["matched_phrase"] == "not specified"
    assert len(profile["samples"]["exact_duplicate_groups"]) == 1


def test_run_profile_writes_state_without_rows(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    state_path = tmp_path / "alignment.pipeline.json"
    _write_jsonl(source, [_row("q", "This answer is long enough.")])

    run_profile(source, state_path=state_path)

    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["source"]["row_count"] == 1
    assert state["profile"]["counts"]["rows_seen"] == 1
    assert state["rows"] == {}
    assert state["additions"] == []
    assert state["phase_runs"][0]["phase"] == "profile"


def test_profile_cli_dispatch_writes_state(tmp_path, capsys) -> None:
    source = tmp_path / "alignment.jsonl"
    state_path = tmp_path / "custom.pipeline.json"
    _write_jsonl(source, [_row("q", "This answer is long enough.")])

    with pytest.raises(SystemExit) as excinfo:
        cli_main(["profile", str(source), "--state", str(state_path)])
    captured = capsys.readouterr()

    assert excinfo.value.code == 0
    assert "[profile] state:" in captured.out
    assert state_path.exists()
