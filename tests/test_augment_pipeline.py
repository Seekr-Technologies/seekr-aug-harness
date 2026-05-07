from __future__ import annotations

import json
from pathlib import Path

import pytest

from sf_aug_harness.augment import run_contestations_augment, run_ground_truth
from sf_aug_harness.cli import main as cli_main
from sf_aug_harness.engine.contestations import ContestationRowResult, ContestationsReport
from sf_aug_harness.export import run_export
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


def _seed(
    question: str = "Seed question?",
    answer: str = "The seed answer contains fact A.",
) -> dict:
    return {
        "test_id": "seed_1",
        "domain": "in-domain",
        "question": question,
        "ground_truth": answer,
        "key_facts": ["fact A"],
        "grading_notes": "Must mention fact A.",
    }


def _contestation_report(status: str = "ok") -> ContestationsReport:
    return ContestationsReport(
        judge_agent_id="judge-1",
        n_rows=1,
        n_ok=1 if status == "ok" else 0,
        n_degraded=0 if status == "ok" else 1,
        n_judge_unavailable=0,
        n_skipped=0,
        rows=[
            ContestationRowResult(
                test_id="contest-1",
                domain="in-domain",
                question="Corrected seed question?",
                ground_truth="Corrected seed answer with fact A.",
                key_facts=["fact A"],
                grading_notes="Must mention fact A.",
                n_revisions=1,
                judge_verdicts=["pass"] if status == "ok" else ["fail"],
                status=status,
                skip_reason=None if status == "ok" else "not accepted",
            )
        ],
    )


def test_augment_ground_truth_adds_generated_rows_and_export_holds_out_seed_question(
    tmp_path,
) -> None:
    source = tmp_path / "alignment.jsonl"
    seeds = tmp_path / "gt.jsonl"
    state_path = default_state_path(source)
    _write_jsonl(
        source,
        [
            _row("Seed question?", "Original seed answer should be held out."),
            _row("Base question?", "This base answer should stay."),
        ],
    )
    _write_jsonl(seeds, [_seed()])

    def fake_expand_seed(seed_path: Path, **kwargs):
        tmp_dir = tmp_path / "expand"
        tmp_dir.mkdir()
        generated = tmp_dir / "generated.jsonl"
        _write_jsonl(
            generated,
            [
                _row("Generated paraphrase?", "Generated answer."),
                _row("Seed question?", "Echoed seed question should be held out."),
            ],
        )
        return generated, tmp_dir

    counts = run_ground_truth(
        source,
        state_path=state_path,
        seeds_path=seeds,
        expand_seed_fn=fake_expand_seed,
    )

    assert counts["seed_rows"] == 1
    assert counts["generated_rows_added"] == 1
    assert counts["generated_seed_holdout"] == 1
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["holdouts"]["trusted_seed_question_keys"] == ["seed question?"]
    assert len(state["additions"]) == 1
    assert state["additions"][0]["source"] == "augment"
    assert state["additions"][0]["mode"] == "ground-truth"

    output = tmp_path / "train.jsonl"
    report = run_export(source, state_path=state_path, output_path=output)
    rows = _read_jsonl(output)
    assert [row["messages"][1]["content"] for row in rows] == [
        "Base question?",
        "Generated paraphrase?",
    ]
    assert report["counts"]["source_rows_seed_holdout"] == 1


def test_augment_ground_truth_export_holds_out_alignment_answer_match_with_warning(
    tmp_path,
) -> None:
    source = tmp_path / "alignment.jsonl"
    seeds = tmp_path / "gt.jsonl"
    state_path = default_state_path(source)
    seed_answer = "The seed answer contains fact A."
    _write_jsonl(
        source,
        [
            _row("Different question?", seed_answer),
            _row("Base question?", "This base answer should stay."),
        ],
    )
    _write_jsonl(seeds, [_seed()])

    def fake_expand_seed(seed_path: Path, **kwargs):
        tmp_dir = tmp_path / "expand-answer"
        tmp_dir.mkdir()
        generated = tmp_dir / "generated.jsonl"
        _write_jsonl(generated, [_row("Generated paraphrase?", "Generated answer.")])
        return generated, tmp_dir

    run_ground_truth(
        source, state_path=state_path, seeds_path=seeds, expand_seed_fn=fake_expand_seed
    )

    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["holdouts"]["trusted_seed_answer_keys"] == [seed_answer.casefold()]
    output = tmp_path / "train.jsonl"
    audit = tmp_path / "train.audit.jsonl"
    report = run_export(source, state_path=state_path, output_path=output, audit_path=audit)
    rows = _read_jsonl(output)
    assert [row["messages"][1]["content"] for row in rows] == [
        "Base question?",
        "Generated paraphrase?",
    ]
    assert report["counts"]["source_rows_seed_holdout"] == 1
    assert report["counts"]["source_rows_seed_answer_holdout"] == 1
    assert report["warnings"][0]["type"] == "trusted_seed_exact_match_holdout"
    holdout_audits = [
        row
        for row in _read_jsonl(audit)
        if row.get("export_reason") == "trusted_seed_exact_match_holdout"
    ]
    assert holdout_audits[0]["matched_fields"] == ["answer"]
    assert "Investigate" in holdout_audits[0]["warning"]


def test_augment_ground_truth_rerun_replaces_same_seed_additions(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    seeds = tmp_path / "gt.jsonl"
    state_path = default_state_path(source)
    _write_jsonl(source, [_row("Base question?", "This base answer should stay.")])
    _write_jsonl(seeds, [_seed()])

    def fake_expand_seed(seed_path: Path, **kwargs):
        tmp_dir = tmp_path / f"expand-{kwargs['fresh_oos']}"
        tmp_dir.mkdir()
        generated = tmp_dir / "generated.jsonl"
        _write_jsonl(generated, [_row(f"Generated {kwargs['fresh_oos']}?", "Generated answer.")])
        return generated, tmp_dir

    run_ground_truth(
        source,
        state_path=state_path,
        seeds_path=seeds,
        fresh_oos=1,
        expand_seed_fn=fake_expand_seed,
    )
    run_ground_truth(
        source,
        state_path=state_path,
        seeds_path=seeds,
        fresh_oos=2,
        expand_seed_fn=fake_expand_seed,
    )

    state = json.loads(state_path.read_text(encoding="utf-8"))
    augment_additions = [
        addition for addition in state["additions"] if addition["source"] == "augment"
    ]
    assert len(augment_additions) == 1
    assert augment_additions[0]["messages"][1]["content"] == "Generated 2?"


def test_augment_ground_truth_rerun_replaces_same_seed_holdouts(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    seeds = tmp_path / "gt.jsonl"
    state_path = default_state_path(source)
    _write_jsonl(
        source,
        [
            _row("Old seed?", "Old seed source answer."),
            _row("Old answer question?", "Old trusted answer with fact A."),
            _row("New seed?", "New trusted answer with fact A."),
            _row("Base question?", "This base answer should stay."),
        ],
    )
    _write_jsonl(seeds, [_seed("Old seed?", "Old trusted answer with fact A.")])
    calls = 0

    def fake_expand_seed(seed_path: Path, **kwargs):
        nonlocal calls
        calls += 1
        tmp_dir = tmp_path / f"expand-holdout-{calls}"
        tmp_dir.mkdir()
        generated = tmp_dir / "generated.jsonl"
        _write_jsonl(generated, [])
        return generated, tmp_dir

    run_ground_truth(
        source, state_path=state_path, seeds_path=seeds, expand_seed_fn=fake_expand_seed
    )
    _write_jsonl(seeds, [_seed("New seed?", "New trusted answer with fact A.")])
    run_ground_truth(
        source, state_path=state_path, seeds_path=seeds, expand_seed_fn=fake_expand_seed
    )

    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["holdouts"]["trusted_seed_question_keys"] == ["new seed?"]
    assert state["holdouts"]["trusted_seed_answer_keys"] == ["new trusted answer with fact a."]
    output = tmp_path / "train.jsonl"
    run_export(source, state_path=state_path, output_path=output)
    assert [row["messages"][1]["content"] for row in _read_jsonl(output)] == [
        "Old seed?",
        "Old answer question?",
        "Base question?",
    ]


def test_augment_ground_truth_cli_zero_generation_records_holdout_without_api(
    tmp_path, capsys
) -> None:
    source = tmp_path / "alignment.jsonl"
    seeds = tmp_path / "gt.jsonl"
    state_path = default_state_path(source)
    _write_jsonl(source, [_row("Seed question?", "Original seed answer should be held out.")])
    _write_jsonl(seeds, [_seed()])

    with pytest.raises(SystemExit) as excinfo:
        cli_main(
            [
                "augment",
                "ground-truth",
                str(source),
                "--state",
                str(state_path),
                "--seeds",
                str(seeds),
                "--in-domain-density",
                "0",
                "--adjacent-density",
                "0",
                "--oos-density",
                "0",
                "--fresh-oos",
                "0",
            ]
        )
    captured = capsys.readouterr()

    assert excinfo.value.code == 0
    assert "[augment] ground-truth additions:" in captured.out
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["holdouts"]["trusted_seed_question_keys"] == ["seed question?"]
    assert state["additions"] == []


def test_augment_ground_truth_rejects_negative_generation_counts(tmp_path, capsys) -> None:
    source = tmp_path / "alignment.jsonl"
    seeds = tmp_path / "gt.jsonl"
    _write_jsonl(source, [_row("Seed question?", "Original seed answer.")])
    _write_jsonl(seeds, [_seed()])

    with pytest.raises(SystemExit) as excinfo:
        cli_main(
            [
                "augment",
                "ground-truth",
                str(source),
                "--seeds",
                str(seeds),
                "--fresh-oos",
                "-1",
            ]
        )
    captured = capsys.readouterr()

    assert excinfo.value.code == 1
    assert "--fresh-oos must be >= 0" in captured.out


def test_augment_contestations_records_report_and_generated_additions(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    contestations = tmp_path / "contestations.jsonl"
    state_path = default_state_path(source)
    _write_jsonl(source, [_row("Base question?", "This base answer should stay.")])
    _write_jsonl(
        contestations,
        [
            {
                "question": "Bad answer question?",
                "ft_output": "bad",
                "contestation": "wrong",
                "domain": "in-domain",
            }
        ],
    )

    def fake_run_contestations(contestations_path, output_path, config, sync_client, async_client):
        seed_path = output_path.with_suffix(".corrected_seed.jsonl")
        _write_jsonl(seed_path, [_seed("Corrected seed question?")])
        assert config.judge_agent_id == "judge-existing"
        assert config.keep_judge is False
        return _contestation_report()

    def fake_expand_seed(seed_path: Path, **kwargs):
        tmp_dir = tmp_path / "expand-contestations"
        tmp_dir.mkdir()
        generated = tmp_dir / "generated.jsonl"
        _write_jsonl(
            generated, [_row("Generated corrected paraphrase?", "Generated corrected answer.")]
        )
        return generated, tmp_dir

    counts = run_contestations_augment(
        source,
        state_path=state_path,
        contestations_path=contestations,
        agent_id="agent-1",
        judge_agent_id="judge-existing",
        expand_seed_fn=fake_expand_seed,
        run_contestations_fn=fake_run_contestations,
        sync_client_factory=lambda: object(),
        async_client_factory=lambda: object(),
    )

    assert counts["contestation_rows_accepted"] == 1
    assert counts["generated_rows_added"] == 1
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["contestations_reports"][0]["report"]["n_ok"] == 1
    assert state["additions"][0]["mode"] == "contestations"
    assert state["additions"][0]["messages"][1]["content"] == "Generated corrected paraphrase?"


def test_augment_contestations_cli_dispatches_without_legacy_path(
    tmp_path, monkeypatch, capsys
) -> None:
    source = tmp_path / "alignment.jsonl"
    contestations = tmp_path / "contestations.jsonl"
    state_path = default_state_path(source)
    _write_jsonl(source, [_row("Base question?", "This base answer should stay.")])
    _write_jsonl(
        contestations,
        [
            {
                "question": "Bad answer question?",
                "ft_output": "bad",
                "contestation": "wrong",
                "domain": "in-domain",
            }
        ],
    )
    observed: dict[str, object] = {}

    def fake_run_contestations_augment(source_path, **kwargs):
        observed["source_path"] = source_path
        observed.update(kwargs)
        return {
            "generated_rows_added": 2,
            "contestation_rows_accepted": 1,
        }

    monkeypatch.setattr(
        "sf_aug_harness.augment.run_contestations_augment",
        fake_run_contestations_augment,
    )

    with pytest.raises(SystemExit) as excinfo:
        cli_main(
            [
                "augment",
                "contestations",
                str(source),
                "--state",
                str(state_path),
                "--contestations",
                str(contestations),
                "--agent-id",
                "agent-1",
                "--draft-candidates",
                "2",
            ]
        )
    captured = capsys.readouterr()

    assert excinfo.value.code == 0
    assert observed["source_path"] == source
    assert observed["contestations_path"] == contestations
    assert observed["agent_id"] == "agent-1"
    assert observed["draft_candidates"] == 2
    assert observed["judge_agent_id"] is None
    assert observed["keep_judge"] is False
    assert "[augment] contestations additions: 2 (accepted=1)" in captured.out


def test_augment_contestations_cli_can_keep_created_judge(tmp_path, monkeypatch, capsys) -> None:
    source = tmp_path / "alignment.jsonl"
    contestations = tmp_path / "contestations.jsonl"
    state_path = default_state_path(source)
    _write_jsonl(source, [_row("Base question?", "This base answer should stay.")])
    _write_jsonl(
        contestations,
        [
            {
                "question": "Bad answer question?",
                "ft_output": "bad",
                "contestation": "wrong",
                "domain": "in-domain",
            }
        ],
    )
    observed: dict[str, object] = {}

    def fake_run_contestations_augment(source_path, **kwargs):
        observed.update(kwargs)
        return {
            "generated_rows_added": 1,
            "contestation_rows_accepted": 1,
            "judge_agent_id": "judge-kept",
        }

    monkeypatch.setattr(
        "sf_aug_harness.augment.run_contestations_augment",
        fake_run_contestations_augment,
    )

    with pytest.raises(SystemExit) as excinfo:
        cli_main(
            [
                "augment",
                "contestations",
                str(source),
                "--state",
                str(state_path),
                "--contestations",
                str(contestations),
                "--agent-id",
                "agent-1",
                "--keep-judge",
            ]
        )
    captured = capsys.readouterr()

    assert excinfo.value.code == 0
    assert observed["keep_judge"] is True
    assert "[augment] kept judge agent: judge-kept" in captured.out


def test_augment_contestations_zero_accepted_records_report_without_additions(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    contestations = tmp_path / "contestations.jsonl"
    state_path = default_state_path(source)
    _write_jsonl(source, [_row("Base question?", "This base answer should stay.")])
    _write_jsonl(
        contestations,
        [
            {
                "question": "Bad answer question?",
                "ft_output": "bad",
                "contestation": "wrong",
                "domain": "in-domain",
            }
        ],
    )

    def fake_run_contestations(contestations_path, output_path, config, sync_client, async_client):
        output_path.with_suffix(".corrected_seed.jsonl").write_text("", encoding="utf-8")
        return _contestation_report(status="degraded")

    with pytest.raises(Exception, match="no accepted corrected rows"):
        run_contestations_augment(
            source,
            state_path=state_path,
            contestations_path=contestations,
            agent_id="agent-1",
            run_contestations_fn=fake_run_contestations,
            sync_client_factory=lambda: object(),
            async_client_factory=lambda: object(),
        )

    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["contestations_reports"][0]["report"]["n_degraded"] == 1
    assert state["additions"] == []


def test_augment_contestations_rejects_invalid_numeric_config_before_clients(tmp_path) -> None:
    source = tmp_path / "alignment.jsonl"
    contestations = tmp_path / "contestations.jsonl"
    _write_jsonl(source, [_row("Base question?", "This base answer should stay.")])
    _write_jsonl(
        contestations,
        [
            {
                "question": "Bad answer question?",
                "ft_output": "bad",
                "contestation": "wrong",
                "domain": "in-domain",
            }
        ],
    )

    def fail_client_factory():
        raise AssertionError("client setup should not run for invalid config")

    with pytest.raises(Exception, match="--draft-candidates must be > 0"):
        run_contestations_augment(
            source,
            contestations_path=contestations,
            agent_id="agent-1",
            draft_candidates=0,
            sync_client_factory=fail_client_factory,
            async_client_factory=fail_client_factory,
        )
