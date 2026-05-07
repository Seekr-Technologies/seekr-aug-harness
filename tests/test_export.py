from __future__ import annotations

import json

import pytest

from sf_aug_harness.cli import main as cli_main
from sf_aug_harness.export import run_export
from sf_aug_harness.state import default_state_path, load_or_create_state, row_id_for, save_state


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


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_export_materializes_active_rows_repairs_and_additions(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    rows = [
        _row("repair me", "40-038"),
        _row("keep me", "This answer is long enough but flagged for review later."),
        _row("exclude me", "This answer is long enough but duplicated."),
    ]
    _write_jsonl(source, rows)
    state_path = default_state_path(source)
    state = load_or_create_state(source, state_path)
    repair_id = row_id_for(1, rows[0])
    excluded_id = row_id_for(3, rows[2])
    state["rows"] = {
        repair_id: {
            "line_number": 1,
            "content_hash": "sha256:x",
            "flags": [{"type": "short_answer"}],
            "repairs": [
                {
                    "type": "short_answer",
                    "status": "accepted",
                    "original_answer": "40-038",
                    "repaired_answer": "The required form is 40-038.",
                }
            ],
        },
        row_id_for(2, rows[1]): {
            "line_number": 2,
            "content_hash": "sha256:y",
            "flags": [{"type": "vague_phrase_candidate"}],
        },
        excluded_id: {
            "line_number": 3,
            "content_hash": "sha256:z",
            "flags": [{"type": "exact_duplicate", "duplicate_of": repair_id}],
        },
    }
    state["additions"] = [
        {
            "id": "mixin_000001",
            "source": "mixin",
            "state": "active",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "What is cheese?"},
                {"role": "assistant", "content": "Cheese is a food made from milk."},
            ],
            "provenance": {"kind": "local_jsonl"},
        }
    ]
    save_state(state_path, state)

    output = tmp_path / "train.jsonl"
    report = run_export(source, state_path=state_path, output_path=output)

    train_rows = _read_jsonl(output)
    assert [row["messages"][1]["content"] for row in train_rows] == [
        "repair me",
        "keep me",
        "exclude me",
        "What is cheese?",
    ]
    assert train_rows[0]["messages"][2]["content"] == "The required form is 40-038."
    assert report["counts"]["source_rows_written"] == 3
    assert report["counts"]["source_rows_review"] == 0
    assert report["counts"]["source_rows_excluded"] == 0
    assert report["counts"]["additions_written"] == 1
    assert report["counts"]["train_rows_written"] == 4
    assert len(_read_jsonl(output.with_suffix(".audit.jsonl"))) == 4
    assert _read_jsonl(output.with_suffix(".review.jsonl")) == []


def test_export_can_blacklist_flags_and_additions(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    rows = [
        _row("repair me", "40-038"),
        _row("keep me", "This answer is long enough."),
        _row("dupe me", "This answer is duplicated."),
    ]
    _write_jsonl(source, rows)
    state_path = default_state_path(source)
    state = load_or_create_state(source, state_path)
    state["rows"] = {
        row_id_for(1, rows[0]): {
            "line_number": 1,
            "content_hash": "sha256:x",
            "flags": [{"type": "short_answer"}],
            "repairs": [
                {
                    "type": "short_answer",
                    "status": "accepted",
                    "original_answer": "40-038",
                    "repaired_answer": "The required form is 40-038.",
                }
            ],
        },
        row_id_for(3, rows[2]): {
            "line_number": 3,
            "content_hash": "sha256:z",
            "flags": [{"type": "exact_duplicate", "duplicate_of": row_id_for(2, rows[1])}],
        },
    }
    state["additions"] = [
        {
            "id": "mixin_000001",
            "source": "mixin",
            "state": "active",
            "messages": _row("mixin q", "mixin a")["messages"],
        }
    ]
    save_state(state_path, state)

    output = tmp_path / "train.jsonl"
    report = run_export(
        source,
        state_path=state_path,
        output_path=output,
        exclude_selectors={"flag:exact_duplicate", "mixin:source:mixin"},
    )

    train_rows = _read_jsonl(output)
    assert [row["messages"][1]["content"] for row in train_rows] == ["repair me", "keep me"]
    assert report["counts"]["source_rows_excluded"] == 1
    assert report["counts"]["additions_excluded"] == 1


def test_export_step_selector_matches_explicit_field_and_any_value(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    rows = [
        _row("short", "40-038"),
        _row("clean", "This answer is long enough."),
    ]
    _write_jsonl(source, rows)
    state_path = default_state_path(source)
    state = load_or_create_state(source, state_path)
    state["rows"] = {
        row_id_for(1, rows[0]): {
            "line_number": 1,
            "content_hash": "sha256:x",
            "flags": [{"type": "short_answer"}],
            "repairs": [
                {
                    "type": "short_answer",
                    "status": "accepted",
                    "original_answer": "40-038",
                    "repaired_answer": "The required form is 40-038.",
                }
            ],
        }
    }
    save_state(state_path, state)

    explicit_output = tmp_path / "explicit.jsonl"
    run_export(
        source,
        state_path=state_path,
        output_path=explicit_output,
        include_selectors={"repair:status:accepted"},
        exclude_selectors={"all"},
    )
    assert [row["messages"][1]["content"] for row in _read_jsonl(explicit_output)] == ["short"]

    shorthand_output = tmp_path / "shorthand.jsonl"
    run_export(
        source,
        state_path=state_path,
        output_path=shorthand_output,
        include_selectors={"repair:accepted"},
        exclude_selectors={"all"},
    )
    assert [row["messages"][1]["content"] for row in _read_jsonl(shorthand_output)] == ["short"]


def test_export_can_whitelist_with_only_and_disable_repairs(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    rows = [
        _row("repair me", "40-038"),
        _row("clean me", "This answer is long enough."),
    ]
    _write_jsonl(source, rows)
    state_path = default_state_path(source)
    state = load_or_create_state(source, state_path)
    state["rows"] = {
        row_id_for(1, rows[0]): {
            "line_number": 1,
            "content_hash": "sha256:x",
            "flags": [{"type": "short_answer"}],
            "repairs": [
                {
                    "type": "short_answer",
                    "status": "accepted",
                    "original_answer": "40-038",
                    "repaired_answer": "The required form is 40-038.",
                }
            ],
        }
    }
    state["additions"] = [
        {
            "id": "augment_000001",
            "source": "augment",
            "mode": "ground-truth",
            "state": "active",
            "messages": _row("augment q", "augment a")["messages"],
        }
    ]
    save_state(state_path, state)

    output = tmp_path / "train.jsonl"
    report = run_export(
        source,
        state_path=state_path,
        output_path=output,
        include_selectors={"repair:accepted"},
        exclude_selectors={"all"},
        no_repairs=True,
    )

    train_rows = _read_jsonl(output)
    assert [row["messages"][1]["content"] for row in train_rows] == ["repair me"]
    assert train_rows[0]["messages"][2]["content"] == "40-038"
    assert report["counts"]["source_rows_written"] == 1
    assert report["counts"]["source_rows_repaired"] == 0
    assert report["counts"]["additions_excluded"] == 1


def test_export_step_selectors_match_addition_metadata(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    _write_jsonl(source, [_row("clean", "This answer is long enough.")])
    state_path = default_state_path(source)
    state = load_or_create_state(source, state_path)
    state["additions"] = [
        {
            "id": "augment_000001",
            "source": "augment",
            "mode": "contestations",
            "state": "active",
            "messages": _row("contest aug", "contest answer")["messages"],
            "provenance": {"fresh_oos": 1},
        },
        {
            "id": "mixin_000001",
            "source": "mixin",
            "state": "active",
            "messages": _row("mixin q", "mixin answer")["messages"],
            "provenance": {"kind": "local_jsonl", "max_rows": 2},
        },
    ]
    save_state(state_path, state)

    output = tmp_path / "train.jsonl"
    run_export(
        source,
        state_path=state_path,
        output_path=output,
        include_selectors={"augment:mode:contestations", "mixin:kind:local_jsonl"},
        exclude_selectors={"all"},
    )

    assert [row["messages"][1]["content"] for row in _read_jsonl(output)] == [
        "contest aug",
        "mixin q",
    ]


def test_export_rejects_existing_outputs_without_force(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    _write_jsonl(source, [_row("q", "This answer is long enough.")])
    state_path = default_state_path(source)
    save_state(state_path, load_or_create_state(source, state_path))
    output = tmp_path / "train.jsonl"
    output.write_text("existing\n", encoding="utf-8")

    with pytest.raises(Exception, match="already exist"):
        run_export(source, state_path=state_path, output_path=output)


def test_export_cli_dispatch_writes_train_file(tmp_path, capsys) -> None:
    source = tmp_path / "alignment.jsonl"
    _write_jsonl(source, [_row("q", "This answer is long enough.")])
    state_path = default_state_path(source)
    save_state(state_path, load_or_create_state(source, state_path))
    output = tmp_path / "train.jsonl"

    with pytest.raises(SystemExit) as excinfo:
        cli_main(["export", str(source), "--state", str(state_path), "--output", str(output)])
    captured = capsys.readouterr()

    assert excinfo.value.code == 0
    assert "[export] output:" in captured.out
    assert _read_jsonl(output)[0]["messages"][1]["content"] == "q"


def test_export_cli_prints_warning_for_trusted_seed_holdout(tmp_path, capsys) -> None:
    source = tmp_path / "alignment.jsonl"
    _write_jsonl(source, [_row("Trusted question?", "This answer is long enough.")])
    state_path = default_state_path(source)
    state = load_or_create_state(source, state_path)
    state["holdouts"] = {
        "trusted_seed_sources": [
            {
                "source": "augment",
                "mode": "ground-truth",
                "path": str(tmp_path / "gt.jsonl"),
                "question_keys": ["trusted question?"],
                "answer_keys": [],
            }
        ],
        "trusted_seed_question_keys": ["trusted question?"],
        "trusted_seed_answer_keys": [],
    }
    save_state(state_path, state)
    output = tmp_path / "train.jsonl"

    with pytest.raises(SystemExit) as excinfo:
        cli_main(["export", str(source), "--state", str(state_path), "--output", str(output)])
    captured = capsys.readouterr()

    assert excinfo.value.code == 0
    assert "[export] WARNING:" in captured.out
    assert _read_jsonl(output) == []
