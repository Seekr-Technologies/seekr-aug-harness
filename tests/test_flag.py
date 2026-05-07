from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from sf_aug_harness.cli import main as cli_main
from sf_aug_harness.flag import parse_checks, run_flag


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


def _flags_by_type(state: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for entry in state["rows"].values():
        for flag in entry.get("flags", []):
            out.setdefault(flag["type"], []).append(flag)
    return out


class _Embeddings:
    def __init__(self, vectors_by_text: dict[str, list[float]]):
        self._vectors_by_text = vectors_by_text
        self.calls: list[list[str]] = []

    async def create(self, *, model: str, input: list[str]):
        self.calls.append(list(input))
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=self._vectors_by_text[text]) for text in input]
        )


class _Client:
    def __init__(self, vectors_by_text: dict[str, list[float]]):
        self.embeddings = _Embeddings(vectors_by_text)


def test_parse_checks_accepts_aliases_in_canonical_order() -> None:
    assert parse_checks("vague,exact,empty,short") == (
        "empty-answer",
        "short",
        "vague",
        "exact-dupe",
    )


def test_run_flag_records_annotations_without_removing_rows(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    state_path = tmp_path / "alignment.pipeline.json"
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

    counts = run_flag(source, state_path=state_path, min_answer_chars=25)

    assert counts["rows_seen"] == 7
    assert counts["flags_added"] == 7
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["source"]["row_count"] == 7
    assert state["phase_runs"][0]["phase"] == "flag"
    flags = _flags_by_type(state)
    assert len(flags["malformed_json"]) == 1
    assert len(flags["not_single_turn_system_user_assistant"]) == 1
    assert len(flags["empty_answer"]) == 1
    assert len(flags["short_answer"]) == 2
    assert len(flags["vague_phrase_candidate"]) == 1
    assert len(flags["exact_duplicate"]) == 1
    assert flags["exact_duplicate"][0]["duplicate_of"].startswith("row_000006_")
    assert source.read_text(encoding="utf-8").startswith("{bad json")


def test_run_flag_rerun_replaces_prior_flag_annotations(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    state_path = tmp_path / "alignment.pipeline.json"
    _write_jsonl(source, [_row("short under default", "40-038")])

    run_flag(source, state_path=state_path, checks=("short",), min_answer_chars=25)
    run_flag(source, state_path=state_path, checks=("short",), min_answer_chars=3)

    state = json.loads(state_path.read_text(encoding="utf-8"))
    flags = _flags_by_type(state)
    assert flags == {}


def test_flag_cli_dispatch_writes_state(tmp_path, capsys) -> None:
    source = tmp_path / "alignment.jsonl"
    state_path = tmp_path / "alignment.pipeline.json"
    _write_jsonl(source, [_row("short", "40-038")])

    with pytest.raises(SystemExit) as excinfo:
        cli_main(["flag", str(source), "--state", str(state_path), "--checks", "short"])
    captured = capsys.readouterr()

    assert excinfo.value.code == 0
    assert "[flag] flags added:" in captured.out
    state = json.loads(state_path.read_text(encoding="utf-8"))
    flags = _flags_by_type(state)
    assert len(flags["short_answer"]) == 1


def test_semantic_dupe_flags_candidates_without_removing_rows(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    state_path = tmp_path / "alignment.pipeline.json"
    rows = [
        _row("What form is required?", "Use form 40-038 for this process."),
        _row("Which form do I use?", "Use form 40-038 for this process."),
        _row("Different", "This answer is unrelated and long enough."),
    ]
    _write_jsonl(source, rows)
    items = [
        "What form is required? Use form 40-038 for this process.",
        "Which form do I use? Use form 40-038 for this process.",
        "Different This answer is unrelated and long enough.",
    ]
    client = _Client(
        {
            items[0]: [1.0, 0.0],
            items[1]: [1.0, 0.0],
            items[2]: [0.0, 1.0],
        }
    )

    counts = run_flag(
        source,
        state_path=state_path,
        checks=("semantic-dupe",),
        async_client=client,
        embed_model="test-model",
        batch_size=2,
        concurrency=1,
    )

    assert counts["semantic_duplicate_candidate"] == 1
    assert source.read_text(encoding="utf-8").count("\n") == 3
    state = json.loads(state_path.read_text(encoding="utf-8"))
    flags = _flags_by_type(state)
    assert len(flags["semantic_duplicate_candidate"]) == 1
    assert flags["semantic_duplicate_candidate"][0]["duplicate_of"].startswith("row_000001_")
    assert flags["semantic_duplicate_candidate"][0]["similarity"] == pytest.approx(1.0)


def test_semantic_dupe_flags_high_similarity_domain_specific_codes_as_candidates(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    state_path = tmp_path / "alignment.pipeline.json"
    rows = [
        _row("Where is this rule?", "It is in section 42-711."),
        _row("Where is this rule?", "It is in section 42-716."),
    ]
    _write_jsonl(source, rows)
    items = [
        "Where is this rule? It is in section 42-711.",
        "Where is this rule? It is in section 42-716.",
    ]
    client = _Client({items[0]: [1.0, 0.0], items[1]: [1.0, 0.0]})

    counts = run_flag(
        source,
        state_path=state_path,
        checks=("semantic-dupe",),
        async_client=client,
        embed_model="test-model",
        batch_size=2,
        concurrency=1,
    )

    assert counts["semantic_duplicate_candidate"] == 1
    state = json.loads(state_path.read_text(encoding="utf-8"))
    flags = _flags_by_type(state)
    assert len(flags["semantic_duplicate_candidate"]) == 1
    assert flags["semantic_duplicate_candidate"][0]["duplicate_of"].startswith("row_000001_")


def test_semantic_dupe_without_api_or_cache_reports_actionable_error(
    tmp_path, capsys, monkeypatch
) -> None:
    source = tmp_path / "alignment.jsonl"
    _write_jsonl(source, [_row("q", "This answer is long enough.")])
    monkeypatch.delenv("SEEKR_API_KEY", raising=False)

    with pytest.raises(SystemExit) as excinfo:
        cli_main(["flag", str(source), "--checks", "semantic-dupe", "--embed-model", "test-model"])
    captured = capsys.readouterr()

    assert excinfo.value.code == 1
    assert "semantic-dupe requires SEEKR_API_KEY" in captured.out
