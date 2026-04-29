from __future__ import annotations

import json

import pytest

from sf_aug_harness.engine.build_gt_aug import _key_facts_covered
from sf_aug_harness.engine.contestations import (
    ContestationsConfig,
    InheritedToolConfig,
    _create_judge_agent,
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
    assert cfg.concurrency == 5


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


def test_validate_drafter_agent_returns_inherited_tool_config() -> None:
    class ToolEnv:
        file_search_index = "index-1"
        top_k = 7
        score_threshold = 0.25

    class Tool:
        name = "file_search"
        tool_env = ToolEnv()

    class Agent:
        tools = [Tool()]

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
