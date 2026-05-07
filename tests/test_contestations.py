from __future__ import annotations

import asyncio
import json

import pytest

from sf_aug_harness.engine.build_gt_aug import _key_facts_covered
from sf_aug_harness.engine.contestations import (
    ContestationRowResult,
    ContestationsConfig,
    InheritedToolConfig,
    _arun_contestations,
    _create_judge_agent,
    _draft_candidate_temperatures,
    _load_contestation_rows,
    _mechanical_key_facts_check,
    _validate_contestation_row,
    validate_drafter_agent,
)


def test_default_config_values() -> None:
    cfg = ContestationsConfig(drafter_agent_id="agent-test")
    assert cfg.judge_model == "Qwen/Qwen2.5-72B-Instruct"
    assert cfg.draft_candidates == 3
    assert cfg.max_revisions == 5
    assert cfg.judge_retries == 5
    assert cfg.judge_reasoning_effort == "performance_optimized"
    assert cfg.concurrency == 2


def test_draft_candidate_count_controls_temperature_count() -> None:
    cfg = ContestationsConfig(drafter_agent_id="agent-test", draft_candidates=1)
    assert _draft_candidate_temperatures(cfg) == [0.2]

    cfg = ContestationsConfig(
        drafter_agent_id="agent-test",
        draft_candidates=5,
        draft_temperatures=[0.1, 0.4],
    )
    assert _draft_candidate_temperatures(cfg) == [0.1, 0.4, 0.4, 0.4, 0.4]


def test_validate_contestation_row_synthesizes_test_id() -> None:
    row = {
        "question": "Q",
        "ft_output": "A",
        "contestation": "C",
        "domain": "in-domain",
    }
    result = _validate_contestation_row(row, idx=7)
    assert result.test_id == "contestations_7"
    assert result.domain == "in-domain"


def test_validate_contestation_row_rejects_invalid_domain() -> None:
    row = {
        "question": "Q",
        "ft_output": "A",
        "contestation": "C",
        "domain": "invalid",
    }
    with pytest.raises(ValueError, match="invalid domain"):
        _validate_contestation_row(row, idx=0)


def test_load_contestation_rows_accepts_jsonl(tmp_path) -> None:
    path = tmp_path / "contestations.jsonl"
    rows = [
        {
            "question": "Q1",
            "ft_output": "A",
            "contestation": "C",
            "domain": "in-domain",
        },
        {
            "question": "Q2",
            "ft_output": "A",
            "contestation": "C",
            "domain": "adjacent-domain",
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    loaded = _load_contestation_rows(path)
    assert [row.question for row in loaded] == ["Q1", "Q2"]


def test_mechanical_key_facts_parity_with_paraphrase_filter() -> None:
    cases = [
        ("The income limit is $1,750/month.", ["$1,750"]),
        ("Single parents are eligible.", ["single parent"]),
        ("The income limit is $1,750/month.", ["Food Stamp Manual"]),
        (
            "The gross income limit for a family of 5 is $1,750/month (130% FPL).",
            ["$1,750", "130% FPL", "family of 5", "Food Stamp Manual"],
        ),
        ("any answer", []),
    ]
    for answer, key_facts in cases:
        assert _mechanical_key_facts_check(answer, key_facts) == _key_facts_covered(
            answer, key_facts
        )


def test_key_facts_gate_handles_internal_slash_and_hyphen() -> None:
    # Regression: hyphenated and slashed tokens in key_facts used to be
    # atomic in the tokenizer, so paraphrases that wrote the same concept
    # without the punctuation ("two parent" vs "two-parent",
    # "non-compliance" vs "non compliance", "hours per week" vs
    # "hours/week") failed both the substring and token-coverage rules.
    # Tokenizer now normalizes internal `/` and `-` to spaces.
    answer = (
        "Single parents must work 30 hours per week, or 20 hours per week "
        "if their youngest child is under age 6. Two parent households must "
        "meet 35 hours combined. Sanctions apply for non compliance."
    )
    key_facts = [
        "30 hours/week single parent",
        "20 hours if child under 6",
        "35 hours two-parent",
        "sanctions for non-compliance",
    ]
    ok, missing = _key_facts_covered(answer, key_facts)
    assert ok, f"expected all facts covered, missing={missing}"
    # parity sibling must agree
    assert _mechanical_key_facts_check(answer, key_facts) == (ok, missing)


def test_validate_drafter_agent_returns_inherited_tool_config() -> None:
    class ToolEnv:
        file_search_index = "index-1"
        top_k = 7
        score_threshold = 0.25

    class Tool:
        name = "file_search"
        tool_env = ToolEnv()

    class Agent:
        def __init__(self) -> None:
            self.tools = [Tool()]

    class Agents:
        def retrieve(self, agent_id: str) -> Agent:
            assert agent_id == "agent-x"
            return Agent()

    class Client:
        agents = Agents()

    config = validate_drafter_agent(Client(), "agent-x")
    assert isinstance(config, InheritedToolConfig)
    assert config.file_search_index == "index-1"
    assert config.drafter_top_k == 7
    assert config.score_threshold == 0.25


def test_create_judge_agent_recovers_partial_create_by_name(monkeypatch) -> None:
    class Agent:
        id = "agent-judge"
        name = "sf-aug-judge-test"

    class Agents:
        def create(self, request):
            self.request = request
            raise RuntimeError("backend created agent but returned 500")

        def list_agents(self):
            return [Agent()]

    class Client:
        agents = Agents()

    monkeypatch.setattr(
        "sf_aug_harness.engine.contestations._judge_agent_name",
        lambda: "sf-aug-judge-test",
    )

    inherited = InheritedToolConfig(
        file_search_index="index-1",
        drafter_top_k=5,
        score_threshold=0.0,
        has_web_search=False,
        web_search_description=None,
    )
    agent = _create_judge_agent(
        Client(),
        inherited=inherited,
        judge_model="Qwen/Qwen2.5-72B-Instruct",
        judge_top_k=10,
    )
    assert agent.id == "agent-judge"


def _contestation_input_row(test_id: str) -> dict[str, str]:
    return {
        "test_id": test_id,
        "question": f"Question {test_id}?",
        "ft_output": f"Old answer {test_id}",
        "contestation": f"Correction request {test_id}",
        "domain": "in-domain",
    }


def _contestation_result(test_id: str, status: str) -> ContestationRowResult:
    return ContestationRowResult(
        test_id=test_id,
        domain="in-domain",
        question=f"Question {test_id}?",
        ground_truth=f"Corrected answer for {test_id} with fact {test_id}.",
        key_facts=[f"fact {test_id}"],
        grading_notes=f"Grade {test_id}",
        n_revisions=1,
        judge_verdicts=["pass"] if status == "ok" else ["fail"],
        status=status,
        skip_reason=None if status == "ok" else f"{status}_reason",
    )


def _stub_contestation_orchestrator(monkeypatch, statuses: dict[str, str]) -> list[str]:
    deleted_agent_ids: list[str] = []

    class JudgeAgent:
        id = "judge-agent-1"

    monkeypatch.setattr(
        "sf_aug_harness.engine.contestations._introspect_drafter_tools",
        lambda client, drafter_agent_id: InheritedToolConfig(
            file_search_index="index-1",
            drafter_top_k=5,
            score_threshold=0.0,
            has_web_search=False,
            web_search_description=None,
        ),
    )
    monkeypatch.setattr(
        "sf_aug_harness.engine.contestations._create_judge_agent",
        lambda *args, **kwargs: JudgeAgent(),
    )
    monkeypatch.setattr(
        "sf_aug_harness.engine.contestations._wait_for_active",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "sf_aug_harness.engine.contestations._delete_judge_agent",
        lambda client, agent_id: deleted_agent_ids.append(agent_id),
    )

    async def fake_run_contestation_row(async_client, *, config, judge_agent_id, row):
        delays = {
            "row-ok-1": 0.03,
            "row-degraded": 0.01,
            "row-ok-2": 0.0,
            "row-judge-unavailable": 0.02,
            "row-skipped": 0.0,
        }
        await asyncio.sleep(delays.get(row.test_id, 0.0))
        return _contestation_result(row.test_id, statuses[row.test_id])

    monkeypatch.setattr(
        "sf_aug_harness.engine.contestations._run_contestation_row",
        fake_run_contestation_row,
    )

    return deleted_agent_ids


def _stub_contestation_orchestrator_with_calls(
    monkeypatch,
    statuses: dict[str, str],
) -> dict[str, list[str]]:
    calls: dict[str, list[str]] = {"created": [], "waited": [], "deleted": [], "used": []}

    class JudgeAgent:
        id = "judge-agent-created"

    monkeypatch.setattr(
        "sf_aug_harness.engine.contestations._introspect_drafter_tools",
        lambda client, drafter_agent_id: InheritedToolConfig(
            file_search_index="index-1",
            drafter_top_k=5,
            score_threshold=0.0,
            has_web_search=False,
            web_search_description=None,
        ),
    )

    def fake_create(*args, **kwargs):
        calls["created"].append("judge-agent-created")
        return JudgeAgent()

    monkeypatch.setattr("sf_aug_harness.engine.contestations._create_judge_agent", fake_create)
    monkeypatch.setattr(
        "sf_aug_harness.engine.contestations._wait_for_active",
        lambda client, agent_id, **kwargs: calls["waited"].append(agent_id),
    )
    monkeypatch.setattr(
        "sf_aug_harness.engine.contestations._delete_judge_agent",
        lambda client, agent_id: calls["deleted"].append(agent_id),
    )

    async def fake_run_contestation_row(async_client, *, config, judge_agent_id, row):
        calls["used"].append(judge_agent_id)
        return _contestation_result(row.test_id, statuses[row.test_id])

    monkeypatch.setattr(
        "sf_aug_harness.engine.contestations._run_contestation_row",
        fake_run_contestation_row,
    )
    return calls


@pytest.mark.asyncio
async def test_contestations_seed_contains_only_ok_rows_and_report_counts_all_statuses(
    tmp_path, monkeypatch
) -> None:
    statuses = {
        "row-ok-1": "ok",
        "row-degraded": "degraded",
        "row-ok-2": "ok",
        "row-judge-unavailable": "judge_unavailable",
        "row-skipped": "skipped",
    }
    contestations_path = tmp_path / "contestations.jsonl"
    contestations_path.write_text(
        "\n".join(json.dumps(_contestation_input_row(test_id)) for test_id in statuses),
        encoding="utf-8",
    )
    deleted_agent_ids = _stub_contestation_orchestrator(monkeypatch, statuses)

    output_path = tmp_path / "augmented.jsonl"
    report = await _arun_contestations(
        contestations_path,
        output_path,
        ContestationsConfig(drafter_agent_id="drafter-1", concurrency=5),
        sync_client=object(),
        async_client=object(),
    )

    seed_path = output_path.with_suffix(".corrected_seed.jsonl")
    seed_rows = [json.loads(line) for line in seed_path.read_text(encoding="utf-8").splitlines()]
    assert [row["test_id"] for row in seed_rows] == ["row-ok-1", "row-ok-2"]

    report_path = output_path.with_suffix(".contestations_report.json")
    report_json = json.loads(report_path.read_text(encoding="utf-8"))
    assert "judge_agent_id" not in report_json
    assert report_json["n_rows"] == 5
    assert report_json["n_ok"] == 2
    assert report_json["n_degraded"] == 1
    assert report_json["n_judge_unavailable"] == 1
    assert report_json["n_skipped"] == 1
    assert [row["test_id"] for row in report_json["rows"]] == list(statuses)
    assert [row["status"] for row in report_json["rows"]] == list(statuses.values())
    assert report.n_ok == 2
    assert deleted_agent_ids == ["judge-agent-1"]
    assert not output_path.with_suffix(".judge_agent_id.txt").exists()


@pytest.mark.asyncio
async def test_contestations_can_reuse_existing_judge_agent_without_delete(
    tmp_path, monkeypatch
) -> None:
    statuses = {"row-ok-1": "ok", "row-ok-2": "ok"}
    contestations_path = tmp_path / "contestations.jsonl"
    contestations_path.write_text(
        "\n".join(json.dumps(_contestation_input_row(test_id)) for test_id in statuses),
        encoding="utf-8",
    )
    calls = _stub_contestation_orchestrator_with_calls(monkeypatch, statuses)

    output_path = tmp_path / "augmented.jsonl"
    report = await _arun_contestations(
        contestations_path,
        output_path,
        ContestationsConfig(
            drafter_agent_id="drafter-1",
            judge_agent_id="judge-agent-existing",
            concurrency=2,
        ),
        sync_client=object(),
        async_client=object(),
    )

    assert report.n_ok == 2
    assert report.judge_agent_id == "judge-agent-existing"
    assert calls["created"] == []
    assert calls["waited"] == ["judge-agent-existing"]
    assert calls["deleted"] == []
    assert calls["used"] == ["judge-agent-existing", "judge-agent-existing"]
    report_json = json.loads(
        output_path.with_suffix(".contestations_report.json").read_text(encoding="utf-8")
    )
    assert report_json["judge_agent_id"] == "judge-agent-existing"
    assert not output_path.with_suffix(".judge_agent_id.txt").exists()


@pytest.mark.asyncio
async def test_contestations_can_keep_created_judge_agent(tmp_path, monkeypatch) -> None:
    statuses = {"row-ok-1": "ok"}
    contestations_path = tmp_path / "contestations.jsonl"
    contestations_path.write_text(
        "\n".join(json.dumps(_contestation_input_row(test_id)) for test_id in statuses),
        encoding="utf-8",
    )
    calls = _stub_contestation_orchestrator_with_calls(monkeypatch, statuses)

    output_path = tmp_path / "augmented.jsonl"
    report = await _arun_contestations(
        contestations_path,
        output_path,
        ContestationsConfig(
            drafter_agent_id="drafter-1",
            keep_judge=True,
            concurrency=1,
        ),
        sync_client=object(),
        async_client=object(),
    )

    assert report.n_ok == 1
    assert report.judge_agent_id == "judge-agent-created"
    assert calls["created"] == ["judge-agent-created"]
    assert calls["waited"] == ["judge-agent-created"]
    assert calls["deleted"] == []
    assert (
        output_path.with_suffix(".judge_agent_id.txt").read_text(encoding="utf-8")
        == "judge-agent-created"
    )
    report_json = json.loads(
        output_path.with_suffix(".contestations_report.json").read_text(encoding="utf-8")
    )
    assert report_json["judge_agent_id"] == "judge-agent-created"


@pytest.mark.asyncio
async def test_contestations_zero_accepted_rows_writes_empty_seed_and_full_report(
    tmp_path, monkeypatch
) -> None:
    statuses = {
        "row-degraded": "degraded",
        "row-judge-unavailable": "judge_unavailable",
        "row-skipped": "skipped",
    }
    contestations_path = tmp_path / "contestations.jsonl"
    contestations_path.write_text(
        "\n".join(json.dumps(_contestation_input_row(test_id)) for test_id in statuses),
        encoding="utf-8",
    )
    _stub_contestation_orchestrator(monkeypatch, statuses)

    output_path = tmp_path / "augmented.jsonl"
    report = await _arun_contestations(
        contestations_path,
        output_path,
        ContestationsConfig(drafter_agent_id="drafter-1", concurrency=3),
        sync_client=object(),
        async_client=object(),
    )

    seed_path = output_path.with_suffix(".corrected_seed.jsonl")
    assert seed_path.read_text(encoding="utf-8") == ""

    report_json = json.loads(
        output_path.with_suffix(".contestations_report.json").read_text(encoding="utf-8")
    )
    assert report_json["n_rows"] == 3
    assert report_json["n_ok"] == 0
    assert report_json["n_degraded"] == 1
    assert report_json["n_judge_unavailable"] == 1
    assert report_json["n_skipped"] == 1
    assert [row["test_id"] for row in report_json["rows"]] == list(statuses)
    assert report.n_ok == 0
