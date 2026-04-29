from __future__ import annotations

import pytest

from sf_aug_harness.engine.augment import dispatch_args, parse_args


def test_contestations_flag_accepted() -> None:
    args = parse_args(
        [
            "--base-input",
            "base.jsonl",
            "--contestations",
            "contestations.jsonl",
            "--agent-id",
            "agent-x",
        ]
    )
    assert args.contestations == "contestations.jsonl"
    assert args.agent_id == "agent-x"


def test_judge_defaults() -> None:
    args = parse_args(
        [
            "--base-input",
            "base.jsonl",
            "--contestations",
            "contestations.jsonl",
            "--agent-id",
            "agent-x",
        ]
    )
    assert args.judge_model == "Qwen/Qwen2.5-72B-Instruct"
    assert args.draft_candidates == 3
    assert args.max_revisions == 5
    assert args.judge_retries == 5
    assert args.judge_top_k is None
    assert args.paraphrase_model == "openai/gpt-oss-120b"


def test_paraphrase_model_override() -> None:
    args = parse_args(
        [
            "--base-input",
            "base.jsonl",
            "--ground-truth-pairs",
            "gt.json",
            "--paraphrase-model",
            "custom/model",
            "--in-domain-density",
            "1",
            "--adjacent-density",
            "2",
            "--oos-density",
            "3",
            "--fresh-oos",
            "0",
        ]
    )
    assert args.paraphrase_model == "custom/model"
    assert args.in_domain_density == 1
    assert args.adjacent_density == 2
    assert args.oos_density == 3
    assert args.fresh_oos == 0


def test_contestations_and_ground_truth_pairs_are_mutually_exclusive() -> None:
    args = parse_args(
        [
            "--base-input",
            "base.jsonl",
            "--contestations",
            "contestations.jsonl",
            "--ground-truth-pairs",
            "gt.json",
            "--agent-id",
            "agent-x",
        ]
    )
    assert dispatch_args(args, argv=[]) == 2


def test_default_mode_requires_agent_id() -> None:
    args = parse_args([])
    assert dispatch_args(args, argv=[]) == 2


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--input", "seed_questions.jsonl"),
        ("--agent-output", "agent_data.jsonl"),
        ("--cot-output", "cot_data.jsonl"),
        ("--search-mode", "both"),
        ("--inference-timeout", "180"),
        ("--inference-retries", "3"),
        ("--limit", "10"),
        ("--model", "openai/gpt-oss-120b"),
        ("--sample", "5"),
        ("--sample-seed", "42"),
    ],
)
def test_agent_trace_flags_are_removed(flag: str, value: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args([flag, value])
    assert excinfo.value.code == 2


@pytest.mark.parametrize("flag", ["--debug", "--cgft-format", "--no-optim-prompts"])
def test_agent_trace_boolean_flags_are_removed(flag: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args([flag])
    assert excinfo.value.code == 2


def test_agent_id_alone_does_not_dispatch_agent_trace() -> None:
    args = parse_args(["--agent-id", "agent-x"])
    assert dispatch_args(args, argv=[]) == 2


def test_help_exits_cleanly() -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--help"])
    assert excinfo.value.code == 0
