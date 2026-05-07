from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from sf_aug_harness.cli import main as cli_main
from sf_aug_harness.export import run_export
from sf_aug_harness.flag import run_flag
from sf_aug_harness.repair import parse_repair_steps, run_repair
from sf_aug_harness.state import default_state_path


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


class _FakeCompletions:
    def __init__(self, payloads: list[dict]):
        self.payloads = list(payloads)
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        payload = self.payloads.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
        )


class _FakeClient:
    def __init__(self, payloads: list[dict]):
        self.chat = SimpleNamespace(completions=_FakeCompletions(payloads))


def test_parse_repair_steps_accepts_short_aliases() -> None:
    assert parse_repair_steps("short-answer,short_answer,short") == ("short",)


def test_repair_short_records_accepted_repair_and_export_applies_it(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    _write_jsonl(source, [_row("What form is required?", "40-038")])
    state_path = default_state_path(source)
    run_flag(source, state_path=state_path, checks=("short",))
    client = _FakeClient(
        [
            {
                "answer": "The required form is 40-038.",
                "reason": "Expanded the terse form number into a sentence.",
            },
            {
                "verdict": "pass",
                "reason": "The repaired answer preserves the original fact and adds no new facts.",
                "added_facts": [],
            },
        ]
    )

    counts = run_repair(source, state_path=state_path, steps=("short",), async_client=client)

    assert counts["repair_attempts"] == 1
    assert counts["repairs_accepted"] == 1
    state = json.loads(state_path.read_text(encoding="utf-8"))
    repair = next(iter(state["rows"].values()))["repairs"][0]
    assert repair["status"] == "accepted"
    assert repair["repaired_answer"] == "The required form is 40-038."

    output = tmp_path / "train.jsonl"
    run_export(source, state_path=state_path, output_path=output)
    assert _read_jsonl(output)[0]["messages"][2]["content"] == "The required form is 40-038."


def test_repair_short_rejects_when_judge_fails_repair(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    _write_jsonl(source, [_row("What form is required?", "40-038")])
    state_path = default_state_path(source)
    run_flag(source, state_path=state_path, checks=("short",))
    client = _FakeClient(
        [
            {
                "answer": "Use the benefits form.",
                "reason": "Expanded without preserving the exact code.",
            },
            {
                "verdict": "fail",
                "reason": "The repaired answer did not preserve the original form number.",
                "added_facts": [],
            },
        ]
    )

    counts = run_repair(source, state_path=state_path, steps=("short",), async_client=client)

    assert counts["repair_attempts"] == 1
    assert counts["repairs_rejected"] == 1
    assert len(client.chat.completions.calls) == 2
    state = json.loads(state_path.read_text(encoding="utf-8"))
    repair = next(iter(state["rows"].values()))["repairs"][0]
    assert repair["status"] == "rejected"
    assert repair["judge"]["mechanical"] is False


def test_repair_cli_requires_steps(tmp_path, capsys) -> None:
    source = tmp_path / "alignment.jsonl"
    _write_jsonl(source, [_row("short", "40-038")])

    with pytest.raises(SystemExit) as excinfo:
        cli_main(["repair", str(source)])
    captured = capsys.readouterr()

    assert excinfo.value.code == 2
    assert "the following arguments are required: --steps" in captured.err


def test_repair_cli_without_key_fails_only_when_short_candidate_exists(
    tmp_path,
    capsys,
    monkeypatch,
) -> None:
    source = tmp_path / "alignment.jsonl"
    _write_jsonl(source, [_row("short", "40-038")])
    state_path = default_state_path(source)
    run_flag(source, state_path=state_path, checks=("short",))
    monkeypatch.delenv("SEEKR_API_KEY", raising=False)

    with pytest.raises(SystemExit) as excinfo:
        cli_main(["repair", str(source), "--state", str(state_path), "--steps", "short"])
    captured = capsys.readouterr()

    assert excinfo.value.code == 1
    assert "SEEKR_API_KEY is required for repair --steps short" in captured.out
