from __future__ import annotations

import json

import pytest

from sf_aug_harness.engine.seeds import (
    SeedValidationError,
    load_seed_file,
    normalize_seed_rows,
)


def _write_seed(tmp_path, text: str):
    path = tmp_path / "seed.json"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "payload_factory",
    [
        lambda rows: json.dumps({"questions": rows}),
        lambda rows: json.dumps(rows),
        lambda rows: "\n".join(json.dumps(row) for row in rows),
    ],
)
def test_load_seed_file_accepts_supported_shapes_and_normalizes_rows(
    tmp_path, payload_factory
) -> None:
    rows = [
        {
            "domain": "in-domain",
            "question": " What is the sample limit? ",
            "ground_truth": " The sample limit is $1,750. ",
            "key_facts": [" $1,750 "],
            "grading_notes": " Include the amount. ",
        },
        {
            "domain": "out-of-domain",
            "question": " Who wrote Hamlet? ",
        },
    ]
    path = _write_seed(tmp_path, payload_factory(rows))

    assert load_seed_file(path) == [
        {
            "test_id": "seed_0001",
            "domain": "in-domain",
            "question": "What is the sample limit?",
            "ground_truth": "The sample limit is $1,750.",
            "key_facts": ["$1,750"],
            "grading_notes": "Include the amount.",
        },
        {
            "test_id": "seed_0002",
            "domain": "out-of-domain",
            "question": "Who wrote Hamlet?",
            "ground_truth": "",
            "key_facts": [],
            "grading_notes": "",
        },
    ]


def test_normalize_seed_rows_rejects_missing_question() -> None:
    with pytest.raises(SeedValidationError, match=r"seed row 1: .*'question'"):
        normalize_seed_rows(
            [
                {
                    "domain": "in-domain",
                    "ground_truth": "The sample limit is $1,750.",
                    "key_facts": ["$1,750"],
                }
            ]
        )


@pytest.mark.parametrize("domain", ["in-domain", "adjacent-domain"])
def test_normalize_seed_rows_requires_ground_truth_for_domain_seed(domain: str) -> None:
    with pytest.raises(SeedValidationError, match=r"seed row 1: .*'ground_truth'"):
        normalize_seed_rows(
            [
                {
                    "domain": domain,
                    "question": "What is the sample limit?",
                    "key_facts": ["$1,750"],
                }
            ]
        )


@pytest.mark.parametrize("domain", ["in-domain", "adjacent-domain"])
def test_normalize_seed_rows_requires_key_facts_for_domain_seed(domain: str) -> None:
    with pytest.raises(SeedValidationError, match=r"seed row 1: .*'key_facts'"):
        normalize_seed_rows(
            [
                {
                    "domain": domain,
                    "question": "What is the sample limit?",
                    "ground_truth": "The sample limit is $1,750.",
                }
            ]
        )


def test_normalize_seed_rows_rejects_invalid_domain() -> None:
    with pytest.raises(SeedValidationError, match="seed row 1: invalid domain"):
        normalize_seed_rows(
            [
                {
                    "domain": "near-domain",
                    "question": "What is the sample limit?",
                    "ground_truth": "The sample limit is $1,750.",
                    "key_facts": ["$1,750"],
                }
            ]
        )


def test_load_seed_file_rejects_empty_seed(tmp_path) -> None:
    path = _write_seed(tmp_path, "\n\n")

    with pytest.raises(SeedValidationError, match="contains no records"):
        load_seed_file(path)


def test_normalize_seed_rows_rejects_duplicate_test_id() -> None:
    with pytest.raises(SeedValidationError, match="seed row 2: duplicate test_id 'gt_1'"):
        normalize_seed_rows(
            [
                {
                    "test_id": "gt_1",
                    "domain": "out-of-domain",
                    "question": "Who wrote Hamlet?",
                },
                {
                    "test_id": "gt_1",
                    "domain": "out-of-domain",
                    "question": "Who painted Guernica?",
                },
            ]
        )
