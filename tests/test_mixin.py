from __future__ import annotations

import json

import pytest

from sf_aug_harness.cli import main as cli_main
from sf_aug_harness.export import run_export
from sf_aug_harness.mixin import run_mixin
from sf_aug_harness.state import default_state_path, load_or_create_state, save_state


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


def test_mixin_adds_deterministic_local_rows_and_export_includes_them(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    mixin = tmp_path / "mixin.jsonl"
    state_path = default_state_path(source)
    _write_jsonl(
        source,
        [
            _row("base 1", "This base answer is long enough."),
            _row("base 2", "This base answer is also long enough."),
        ],
    )
    _write_jsonl(
        mixin,
        [
            _row("mixin 1", "Mixin answer 1."),
            _row("mixin 2", "Mixin answer 2."),
            _row("mixin 3", "Mixin answer 3."),
        ],
    )
    save_state(state_path, load_or_create_state(source, state_path))

    counts = run_mixin(source, state_path=state_path, mixin_path=mixin, ratio=0.5, seed=7)

    assert counts["mixin_rows_seen"] == 3
    assert counts["mixin_rows_selected"] == 1
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert len(state["additions"]) == 1
    assert state["additions"][0]["source"] == "mixin"
    assert state["additions"][0]["provenance"]["path"] == str(mixin.resolve())

    output = tmp_path / "train.jsonl"
    run_export(source, state_path=state_path, output_path=output)
    rows = _read_jsonl(output)
    assert len(rows) == 3
    assert rows[-1]["messages"][1]["content"].startswith("mixin ")


def test_mixin_rerun_replaces_same_mixin_source(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    mixin = tmp_path / "mixin.jsonl"
    state_path = default_state_path(source)
    _write_jsonl(source, [_row("base", "This base answer is long enough.")])
    _write_jsonl(mixin, [_row("mixin 1", "Mixin answer 1."), _row("mixin 2", "Mixin answer 2.")])
    save_state(state_path, load_or_create_state(source, state_path))

    run_mixin(source, state_path=state_path, mixin_path=mixin, max_rows=1, seed=1)
    run_mixin(source, state_path=state_path, mixin_path=mixin, max_rows=1, seed=2)

    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert len(state["additions"]) == 1
    assert state["phase_runs"][-1]["phase"] == "mixin"


def test_mixin_cli_dispatch(tmp_path, capsys) -> None:
    source = tmp_path / "alignment.jsonl"
    mixin = tmp_path / "mixin.jsonl"
    state_path = default_state_path(source)
    _write_jsonl(source, [_row("base", "This base answer is long enough.")])
    _write_jsonl(mixin, [_row("mixin", "Mixin answer.")])

    with pytest.raises(SystemExit) as excinfo:
        cli_main(["mixin", str(source), "--state", str(state_path), "--mixin", str(mixin)])
    captured = capsys.readouterr()

    assert excinfo.value.code == 0
    assert "[mixin] additions:" in captured.out
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert len(state["additions"]) == 1


def test_mixin_rejects_non_chat_rows(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    mixin = tmp_path / "mixin.jsonl"
    state_path = default_state_path(source)
    _write_jsonl(source, [_row("base", "This base answer is long enough.")])
    _write_jsonl(mixin, [{"prompt": "bad"}])
    save_state(state_path, load_or_create_state(source, state_path))

    with pytest.raises(Exception, match="expected object with chat messages"):
        run_mixin(source, state_path=state_path, mixin_path=mixin)
