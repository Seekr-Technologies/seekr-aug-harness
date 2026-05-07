from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sf_aug_harness.engine.clean import MIN_ANSWER_LENGTH, VAGUE_PHRASES
from sf_aug_harness.state import (
    PipelineStateError,
    append_phase_run,
    content_hash,
    default_state_path,
    load_or_create_state,
    row_id_for,
    save_state,
    utc_now_iso,
)


def _message_roles(messages: object) -> list[str]:
    if not isinstance(messages, list):
        return []
    roles: list[str] = []
    for message in messages:
        if isinstance(message, dict):
            role = message.get("role")
            roles.append(role if isinstance(role, str) else "<missing>")
        else:
            roles.append("<non-object>")
    return roles


def _single_turn_messages(row: Any) -> list[dict[str, Any]] | None:
    if not isinstance(row, dict):
        return None
    messages = row.get("messages")
    if (
        isinstance(messages, list)
        and len(messages) == 3
        and all(isinstance(message, dict) for message in messages)
        and messages[0].get("role") == "system"
        and messages[1].get("role") == "user"
        and messages[2].get("role") == "assistant"
        and isinstance(messages[0].get("content"), str)
        and isinstance(messages[1].get("content"), str)
        and isinstance(messages[2].get("content"), str)
    ):
        return messages
    return None


def _matched_vague_phrase(answer: str) -> str | None:
    answer_lower = answer.lower()
    for phrase in VAGUE_PHRASES:
        if phrase in answer_lower:
            return phrase
    return None


def _percentile(values: list[int], pct: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * pct)
    return ordered[index]


def _answer_length_summary(lengths: list[int], *, min_answer_chars: int) -> dict[str, Any]:
    if not lengths:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "p50": None,
            "p90": None,
            "buckets": {
                "empty": 0,
                f"short_lt_{min_answer_chars}": 0,
                "25_99": 0,
                "100_249": 0,
                "250_plus": 0,
            },
        }

    buckets = {
        "empty": 0,
        f"short_lt_{min_answer_chars}": 0,
        "25_99": 0,
        "100_249": 0,
        "250_plus": 0,
    }
    for length in lengths:
        if length == 0:
            buckets["empty"] += 1
        elif length < min_answer_chars:
            buckets[f"short_lt_{min_answer_chars}"] += 1
        elif length < 100:
            buckets["25_99"] += 1
        elif length < 250:
            buckets["100_249"] += 1
        else:
            buckets["250_plus"] += 1

    return {
        "count": len(lengths),
        "min": min(lengths),
        "max": max(lengths),
        "mean": round(sum(lengths) / len(lengths), 2),
        "p50": _percentile(lengths, 0.50),
        "p90": _percentile(lengths, 0.90),
        "buckets": buckets,
    }


def _append_sample(samples: list[dict[str, Any]], sample: dict[str, Any], *, limit: int) -> None:
    if len(samples) < limit:
        samples.append(sample)


def build_profile(
    source_path: Path,
    *,
    min_answer_chars: int = MIN_ANSWER_LENGTH,
    sample_limit: int = 5,
) -> dict[str, Any]:
    counts = {
        "rows_seen": 0,
        "malformed_json": 0,
        "valid_json": 0,
        "single_turn_system_user_assistant": 0,
        "not_single_turn_system_user_assistant": 0,
        "empty_answer": 0,
        "short_answer_candidates": 0,
        "vague_phrase_candidates": 0,
    }
    samples: dict[str, list[dict[str, Any]]] = {
        "malformed_json": [],
        "not_single_turn_system_user_assistant": [],
        "empty_answer": [],
        "short_answer_candidates": [],
        "vague_phrase_candidates": [],
        "exact_duplicate_groups": [],
    }
    answer_lengths: list[int] = []
    exact_qa_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    vague_phrase_counts: Counter[str] = Counter()

    with source_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            counts["rows_seen"] += 1
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                counts["malformed_json"] += 1
                _append_sample(
                    samples["malformed_json"],
                    {"line_number": line_number, "error": exc.msg, "line": raw[:200]},
                    limit=sample_limit,
                )
                continue

            counts["valid_json"] += 1
            row_id = row_id_for(line_number, row)
            messages = _single_turn_messages(row)
            if messages is None:
                counts["not_single_turn_system_user_assistant"] += 1
                raw_messages = row.get("messages") if isinstance(row, dict) else None
                _append_sample(
                    samples["not_single_turn_system_user_assistant"],
                    {
                        "line_number": line_number,
                        "row_id": row_id,
                        "row_type": type(row).__name__,
                        "roles": _message_roles(raw_messages),
                    },
                    limit=sample_limit,
                )
                continue

            counts["single_turn_system_user_assistant"] += 1
            question = messages[1]["content"]
            answer = messages[2]["content"]
            answer_len = len(answer)
            answer_lengths.append(answer_len)

            if answer_len == 0:
                counts["empty_answer"] += 1
                _append_sample(
                    samples["empty_answer"],
                    {"line_number": line_number, "row_id": row_id, "question": question},
                    limit=sample_limit,
                )
            if answer_len < min_answer_chars:
                counts["short_answer_candidates"] += 1
                _append_sample(
                    samples["short_answer_candidates"],
                    {
                        "line_number": line_number,
                        "row_id": row_id,
                        "answer": answer,
                        "answer_chars": answer_len,
                    },
                    limit=sample_limit,
                )

            matched = _matched_vague_phrase(answer)
            if matched is not None:
                counts["vague_phrase_candidates"] += 1
                vague_phrase_counts[matched] += 1
                _append_sample(
                    samples["vague_phrase_candidates"],
                    {
                        "line_number": line_number,
                        "row_id": row_id,
                        "matched_phrase": matched,
                        "answer": answer,
                    },
                    limit=sample_limit,
                )

            qa_key = content_hash(
                {
                    "question": question.strip(),
                    "answer": answer.strip(),
                }
            )
            exact_qa_groups[qa_key].append(
                {
                    "line_number": line_number,
                    "row_id": row_id,
                    "question": question,
                    "answer": answer,
                }
            )

    duplicate_groups = [group for group in exact_qa_groups.values() if len(group) > 1]
    duplicate_rows = sum(len(group) - 1 for group in duplicate_groups)
    for group in duplicate_groups[:sample_limit]:
        samples["exact_duplicate_groups"].append(
            {
                "kept_row_id": group[0]["row_id"],
                "duplicate_row_ids": [item["row_id"] for item in group[1:]],
                "question": group[0]["question"],
                "answer": group[0]["answer"],
            }
        )

    return {
        "generated_at": utc_now_iso(),
        "config": {
            "min_answer_chars": min_answer_chars,
            "sample_limit": sample_limit,
            "vague_phrases_count": len(VAGUE_PHRASES),
        },
        "counts": {
            **counts,
            "exact_duplicate_groups": len(duplicate_groups),
            "exact_duplicate_rows": duplicate_rows,
        },
        "answer_length": _answer_length_summary(
            answer_lengths,
            min_answer_chars=min_answer_chars,
        ),
        "vague_phrase_counts": dict(vague_phrase_counts.most_common()),
        "samples": samples,
    }


def run_profile(
    source_path: Path,
    *,
    state_path: Path | None = None,
    min_answer_chars: int = MIN_ANSWER_LENGTH,
    sample_limit: int = 5,
) -> dict[str, Any]:
    source_path = source_path.resolve()
    state_path = state_path or default_state_path(source_path)
    started_at = utc_now_iso()
    state = load_or_create_state(source_path, state_path)
    profile = build_profile(
        source_path,
        min_answer_chars=min_answer_chars,
        sample_limit=sample_limit,
    )
    state["profile"] = profile
    append_phase_run(
        state,
        phase="profile",
        started_at=started_at,
        config=profile["config"],
        counts=profile["counts"],
    )
    save_state(state_path, state)
    return profile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Profile an alignment JSONL dataset without changing rows."
    )
    parser.add_argument("source", type=Path, help="Path to source alignment JSONL")
    parser.add_argument("--state", type=Path, default=None, help="Pipeline state JSON path")
    parser.add_argument(
        "--min-answer-chars",
        type=int,
        default=MIN_ANSWER_LENGTH,
        help=f"Short-answer candidate threshold (default {MIN_ANSWER_LENGTH})",
    )
    parser.add_argument(
        "--sample-limit", type=int, default=5, help="Sample rows per profile category"
    )
    args = parser.parse_args(argv)

    if args.min_answer_chars < 0:
        parser.error("--min-answer-chars must be >= 0")
    if args.sample_limit < 0:
        parser.error("--sample-limit must be >= 0")

    try:
        profile = run_profile(
            args.source,
            state_path=args.state,
            min_answer_chars=args.min_answer_chars,
            sample_limit=args.sample_limit,
        )
    except PipelineStateError as exc:
        print(f"error: {exc}")
        return 1

    state_path = args.state or default_state_path(args.source.resolve())
    counts = profile["counts"]
    print(f"[profile] state: {state_path}")
    print(
        "[profile] rows: "
        f"{counts['rows_seen']:,} "
        f"(single_turn={counts['single_turn_system_user_assistant']:,}, "
        f"malformed={counts['malformed_json']:,}, "
        f"invalid_shape={counts['not_single_turn_system_user_assistant']:,})"
    )
    print(
        "[profile] candidates: "
        f"empty={counts['empty_answer']:,}, "
        f"short={counts['short_answer_candidates']:,}, "
        f"vague={counts['vague_phrase_candidates']:,}, "
        f"exact_duplicate_rows={counts['exact_duplicate_rows']:,}"
    )
    return 0
