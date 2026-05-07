"""Shared loading and validation helpers for ground-truth seed rows."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

VALID_SEED_DOMAINS = frozenset({"in-domain", "adjacent-domain", "out-of-domain"})


class SeedRow(TypedDict):
    test_id: str
    domain: str
    question: str
    ground_truth: str
    key_facts: list[str]
    grading_notes: str


@dataclass
class SeedValidationError(ValueError):
    """Validation failure with a user-facing row location and reason."""

    reason: str
    row_index: int | None = None

    def __str__(self) -> str:
        if self.row_index is None:
            return f"seed validation error: {self.reason}"
        return f"seed row {self.row_index}: {self.reason}"


def synth_seed_test_id(row_index: int) -> str:
    """Return the deterministic test_id for a 1-based seed row index."""

    return f"seed_{row_index:04d}"


def load_seed_file(seed_path: str | Path) -> list[SeedRow]:
    """Load, normalize, and validate seed rows from JSON or JSONL.

    Accepted file shapes:
      - JSON object with a top-level ``questions`` array
      - JSON array of records
      - JSONL with one record per non-empty line

    Empty files and schema violations raise ``SeedValidationError``.
    """

    path = Path(seed_path)
    text = path.read_text(encoding="utf-8").strip()
    records = parse_seed_text(text)
    return normalize_seed_rows(records)


def parse_seed_text(text: str) -> list[Any]:
    """Parse seed text into raw records without validating row fields."""

    text = text.strip()
    if not text:
        raise SeedValidationError("seed file contains no records")

    if text[0] in ("{", "["):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = None
        else:
            if isinstance(obj, dict):
                questions = obj.get("questions")
                if isinstance(questions, list):
                    return questions
                return [obj]
            if isinstance(obj, list):
                return obj
            raise SeedValidationError("top-level JSON must be an object or array")

    records: list[Any] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SeedValidationError(f"invalid JSON: {exc.msg}", row_index=line_number) from exc
    if not records:
        raise SeedValidationError("seed file contains no records")
    return records


def normalize_seed_rows(records: Sequence[Any]) -> list[SeedRow]:
    """Validate raw records and return full internal seed-row dictionaries."""

    if not records:
        raise SeedValidationError("seed file contains no records")

    normalized: list[SeedRow] = []
    seen_test_ids: dict[str, int] = {}
    for row_index, record in enumerate(records, start=1):
        row = _normalize_seed_row(record, row_index)
        test_id = row["test_id"]
        if test_id in seen_test_ids:
            first_row = seen_test_ids[test_id]
            raise SeedValidationError(
                f"duplicate test_id '{test_id}' first seen at row {first_row}",
                row_index=row_index,
            )
        seen_test_ids[test_id] = row_index
        normalized.append(row)
    return normalized


def _normalize_seed_row(record: Any, row_index: int) -> SeedRow:
    if not isinstance(record, Mapping):
        raise SeedValidationError("record must be a JSON object", row_index=row_index)

    question = _required_string(record, "question", row_index)
    domain = _required_string(record, "domain", row_index)
    if domain not in VALID_SEED_DOMAINS:
        raise SeedValidationError(
            f"invalid domain '{domain}'. Must be one of {sorted(VALID_SEED_DOMAINS)}",
            row_index=row_index,
        )

    test_id = _optional_string(record, "test_id", row_index)
    if not test_id:
        test_id = synth_seed_test_id(row_index)

    ground_truth = _optional_string(record, "ground_truth", row_index)
    key_facts = _optional_key_facts(record, row_index)
    if domain in {"in-domain", "adjacent-domain"}:
        if not ground_truth:
            raise SeedValidationError(
                "missing or empty required field 'ground_truth'",
                row_index=row_index,
            )
        if not key_facts:
            raise SeedValidationError(
                "missing or empty required field 'key_facts'",
                row_index=row_index,
            )

    grading_notes = _optional_string(record, "grading_notes", row_index)

    return {
        "test_id": test_id,
        "domain": domain,
        "question": question,
        "ground_truth": ground_truth,
        "key_facts": key_facts,
        "grading_notes": grading_notes,
    }


def _required_string(record: Mapping[str, Any], field_name: str, row_index: int) -> str:
    value = record.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise SeedValidationError(
            f"missing or empty required field '{field_name}'",
            row_index=row_index,
        )
    return value.strip()


def _optional_string(record: Mapping[str, Any], field_name: str, row_index: int) -> str:
    value = record.get(field_name)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise SeedValidationError(
            f"field '{field_name}' must be a string",
            row_index=row_index,
        )
    return value.strip()


def _optional_key_facts(record: Mapping[str, Any], row_index: int) -> list[str]:
    value = record.get("key_facts")
    if value is None:
        return []
    if not isinstance(value, list):
        raise SeedValidationError(
            "field 'key_facts' must be a list of non-empty strings",
            row_index=row_index,
        )

    normalized: list[str] = []
    for item_index, item in enumerate(value, start=1):
        if not isinstance(item, str) or not item.strip():
            raise SeedValidationError(
                f"field 'key_facts' item {item_index} must be a non-empty string",
                row_index=row_index,
            )
        normalized.append(item.strip())
    return normalized
