from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from sf_aug_harness.engine.clean import MIN_ANSWER_LENGTH, VAGUE_PHRASES
from sf_aug_harness.engine.dedupe import (
    DEFAULT_DEDUPE_THRESHOLD,
    dedupe_result_cache_key,
    dedupe_via_embeddings,
    embedding_cache_key,
)
from sf_aug_harness.engine.runtime_paths import cache_dir
from sf_aug_harness.state import (
    PipelineStateError,
    append_phase_run,
    content_hash,
    default_state_path,
    load_or_create_state,
    raw_content_hash,
    row_id_for,
    row_id_for_raw,
    save_state,
    utc_now_iso,
)

CHECK_ORDER = (
    "malformed",
    "chat-shape",
    "empty-answer",
    "short",
    "vague",
    "exact-dupe",
    "semantic-dupe",
)
CHECK_ALIASES = {
    "malformed": "malformed",
    "json": "malformed",
    "chat-shape": "chat-shape",
    "shape": "chat-shape",
    "empty": "empty-answer",
    "empty-answer": "empty-answer",
    "short": "short",
    "vague": "vague",
    "exact": "exact-dupe",
    "exact-dupe": "exact-dupe",
    "exact-dedupe": "exact-dupe",
    "semantic": "semantic-dupe",
    "semantic-dupe": "semantic-dupe",
    "semantic-dedupe": "semantic-dupe",
}
DEFAULT_CHECKS = (
    "malformed",
    "chat-shape",
    "empty-answer",
    "short",
    "vague",
    "exact-dupe",
)
FLAG_TYPES_BY_CHECK = {
    "malformed": {"malformed_json"},
    "chat-shape": {"not_single_turn_system_user_assistant"},
    "empty-answer": {"empty_answer"},
    "short": {"short_answer"},
    "vague": {"vague_phrase_candidate"},
    "exact-dupe": {"exact_duplicate"},
    "semantic-dupe": {"semantic_duplicate_candidate"},
}


def parse_checks(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return DEFAULT_CHECKS
    pieces = [piece.strip().lower() for piece in raw.split(",")]
    if not pieces or any(not piece for piece in pieces):
        raise ValueError("--checks must be a comma-separated list")
    unknown = [piece for piece in pieces if piece not in CHECK_ALIASES]
    if unknown:
        raise ValueError(
            f"unknown --checks value(s): {', '.join(unknown)}; allowed: {', '.join(CHECK_ORDER)}"
        )
    requested = {CHECK_ALIASES[piece] for piece in pieces}
    return tuple(check for check in CHECK_ORDER if check in requested)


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


def _row_entry(
    state: dict[str, Any],
    *,
    row_id: str,
    line_number: int,
    row_hash: str,
) -> dict[str, Any]:
    rows = state.setdefault("rows", {})
    if not isinstance(rows, dict):
        raise PipelineStateError("pipeline state rows must be an object")
    entry = rows.setdefault(
        row_id,
        {
            "line_number": line_number,
            "content_hash": row_hash,
            "flags": [],
        },
    )
    entry.setdefault("line_number", line_number)
    entry.setdefault("content_hash", row_hash)
    entry.setdefault("flags", [])
    return entry


def _clear_requested_flags(state: dict[str, Any], checks: tuple[str, ...]) -> None:
    removed_types = set().union(*(FLAG_TYPES_BY_CHECK[check] for check in checks))
    rows = state.get("rows", {})
    if not isinstance(rows, dict):
        return
    for entry in rows.values():
        flags = entry.get("flags")
        if not isinstance(flags, list):
            continue
        entry["flags"] = [
            flag
            for flag in flags
            if not (
                isinstance(flag, dict)
                and flag.get("source_phase") == "flag"
                and flag.get("type") in removed_types
            )
        ]


def _add_flag(entry: dict[str, Any], flag: dict[str, Any]) -> None:
    flags = entry.setdefault("flags", [])
    if not isinstance(flags, list):
        entry["flags"] = flags = []
    flags.append({"source_phase": "flag", **flag})


def run_flag(
    source_path: Path,
    *,
    state_path: Path | None = None,
    checks: tuple[str, ...] = DEFAULT_CHECKS,
    min_answer_chars: int = MIN_ANSWER_LENGTH,
    dedupe_threshold: float = DEFAULT_DEDUPE_THRESHOLD,
    embed_model: str = "intfloat/e5-mistral-7b-instruct",
    batch_size: int = 64,
    concurrency: int = 10,
    async_client=None,
) -> dict[str, Any]:
    source_path = source_path.resolve()
    state_path = state_path or default_state_path(source_path)
    started_at = utc_now_iso()
    state = load_or_create_state(source_path, state_path)
    _clear_requested_flags(state, checks)

    counts = {
        "rows_seen": 0,
        "flags_added": 0,
        "malformed_json": 0,
        "not_single_turn_system_user_assistant": 0,
        "empty_answer": 0,
        "short_answer": 0,
        "vague_phrase_candidate": 0,
        "exact_duplicate": 0,
        "semantic_duplicate_candidate": 0,
        "semantic_result_cache_hit": False,
        "semantic_embedding_cache_hit": False,
        "semantic_embeddings_loaded": 0,
        "semantic_embeddings_created": 0,
    }
    exact_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    semantic_items: list[str] = []
    semantic_rows: list[dict[str, Any]] = []

    with source_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            counts["rows_seen"] += 1
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                if "malformed" in checks:
                    row_id = row_id_for_raw(line_number, raw)
                    entry = _row_entry(
                        state,
                        row_id=row_id,
                        line_number=line_number,
                        row_hash=raw_content_hash(raw),
                    )
                    _add_flag(entry, {"type": "malformed_json", "error": exc.msg})
                    counts["flags_added"] += 1
                    counts["malformed_json"] += 1
                continue

            row_id = row_id_for(line_number, row)
            row_hash = content_hash(row)
            messages = _single_turn_messages(row)
            if messages is None:
                if "chat-shape" in checks:
                    raw_messages = row.get("messages") if isinstance(row, dict) else None
                    entry = _row_entry(
                        state,
                        row_id=row_id,
                        line_number=line_number,
                        row_hash=row_hash,
                    )
                    _add_flag(
                        entry,
                        {
                            "type": "not_single_turn_system_user_assistant",
                            "row_type": type(row).__name__,
                            "roles": _message_roles(raw_messages),
                        },
                    )
                    counts["flags_added"] += 1
                    counts["not_single_turn_system_user_assistant"] += 1
                continue

            question = messages[1]["content"]
            answer = messages[2]["content"]
            answer_len = len(answer)
            if "empty-answer" in checks and answer_len == 0:
                entry = _row_entry(state, row_id=row_id, line_number=line_number, row_hash=row_hash)
                _add_flag(entry, {"type": "empty_answer"})
                counts["flags_added"] += 1
                counts["empty_answer"] += 1
            if "short" in checks and answer_len < min_answer_chars:
                entry = _row_entry(state, row_id=row_id, line_number=line_number, row_hash=row_hash)
                _add_flag(
                    entry,
                    {
                        "type": "short_answer",
                        "answer_chars": answer_len,
                        "threshold": min_answer_chars,
                    },
                )
                counts["flags_added"] += 1
                counts["short_answer"] += 1
            matched = _matched_vague_phrase(answer) if "vague" in checks else None
            if matched is not None:
                entry = _row_entry(state, row_id=row_id, line_number=line_number, row_hash=row_hash)
                _add_flag(entry, {"type": "vague_phrase_candidate", "matched_phrase": matched})
                counts["flags_added"] += 1
                counts["vague_phrase_candidate"] += 1

            if "exact-dupe" in checks:
                qa_key = content_hash({"question": question.strip(), "answer": answer.strip()})
                exact_groups[qa_key].append(
                    {
                        "row_id": row_id,
                        "line_number": line_number,
                        "row_hash": row_hash,
                    }
                )
            if "semantic-dupe" in checks:
                semantic_items.append(f"{question} {answer}")
                semantic_rows.append(
                    {
                        "row_id": row_id,
                        "line_number": line_number,
                        "row_hash": row_hash,
                    }
                )

    if "exact-dupe" in checks:
        for group in exact_groups.values():
            if len(group) <= 1:
                continue
            kept = group[0]
            for duplicate in group[1:]:
                entry = _row_entry(
                    state,
                    row_id=duplicate["row_id"],
                    line_number=duplicate["line_number"],
                    row_hash=duplicate["row_hash"],
                )
                _add_flag(
                    entry,
                    {
                        "type": "exact_duplicate",
                        "duplicate_of": kept["row_id"],
                    },
                )
                counts["flags_added"] += 1
                counts["exact_duplicate"] += 1

    if "semantic-dupe" in checks and semantic_items:
        dedupe_cache_dir = cache_dir()
        embedding_path = (
            dedupe_cache_dir
            / f"prepare-embeddings-{embedding_cache_key(semantic_items, model=embed_model)}.npz"
        )
        result_path = dedupe_cache_dir / (
            "prepare-dedupe-result-"
            f"{dedupe_result_cache_key(semantic_items, model=embed_model, threshold=dedupe_threshold)}.json"
        )
        checkpoint_path = dedupe_cache_dir / f"pipeline-flag-dedupe-{result_path.stem}.pkl"
        client = async_client
        if client is None and "SEEKR_API_KEY" in os.environ:
            from seekrai import AsyncSeekrFlow

            client = AsyncSeekrFlow(api_key=os.environ["SEEKR_API_KEY"])

        async def _run_dedupe():
            return await dedupe_via_embeddings(
                semantic_items,
                client,
                model=embed_model,
                threshold=dedupe_threshold,
                batch_size=batch_size,
                concurrency=concurrency,
                checkpoint_path=checkpoint_path,
                embedding_cache_path=embedding_path,
                result_cache_path=result_path,
            )

        try:
            stats = asyncio.run(_run_dedupe())
        except RuntimeError as exc:
            if "async_client is required" in str(exc):
                raise PipelineStateError(
                    "semantic-dupe requires SEEKR_API_KEY unless a matching embedding/result cache exists"
                ) from exc
            raise

        counts["semantic_result_cache_hit"] = stats.result_cache_hit
        counts["semantic_embedding_cache_hit"] = stats.embedding_cache_hit
        counts["semantic_embeddings_loaded"] = stats.n_embeddings_loaded
        counts["semantic_embeddings_created"] = stats.n_embeddings_created
        for pair in stats.dropped_pairs:
            dropped = semantic_rows[pair["dropped_idx"]]
            kept = semantic_rows[pair["kept_idx"]]
            entry = _row_entry(
                state,
                row_id=dropped["row_id"],
                line_number=dropped["line_number"],
                row_hash=dropped["row_hash"],
            )
            _add_flag(
                entry,
                {
                    "type": "semantic_duplicate_candidate",
                    "duplicate_of": kept["row_id"],
                    "similarity": pair["similarity"],
                    "threshold": dedupe_threshold,
                    "embed_model": embed_model,
                },
            )
            counts["flags_added"] += 1
            counts["semantic_duplicate_candidate"] += 1

    config = {
        "checks": list(checks),
        "min_answer_chars": min_answer_chars if "short" in checks else None,
        "vague_phrases_count": len(VAGUE_PHRASES) if "vague" in checks else None,
        "dedupe_threshold": dedupe_threshold if "semantic-dupe" in checks else None,
        "embed_model": embed_model if "semantic-dupe" in checks else None,
        "batch_size": batch_size if "semantic-dupe" in checks else None,
        "concurrency": concurrency if "semantic-dupe" in checks else None,
    }
    append_phase_run(state, phase="flag", started_at=started_at, config=config, counts=counts)
    save_state(state_path, state)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Flag row-level quality issues into pipeline state."
    )
    parser.add_argument("source", type=Path, help="Path to source alignment JSONL")
    parser.add_argument("--state", type=Path, default=None, help="Pipeline state JSON path")
    parser.add_argument(
        "--checks",
        default=None,
        help="Comma-separated checks: malformed,chat-shape,empty-answer,short,vague,exact-dupe,semantic-dupe",
    )
    parser.add_argument(
        "--min-answer-chars",
        type=int,
        default=MIN_ANSWER_LENGTH,
        help=f"Short-answer flag threshold (default {MIN_ANSWER_LENGTH})",
    )
    parser.add_argument(
        "--dedupe-threshold",
        type=float,
        default=DEFAULT_DEDUPE_THRESHOLD,
        help=f"Semantic duplicate threshold (default {DEFAULT_DEDUPE_THRESHOLD})",
    )
    parser.add_argument(
        "--embed-model",
        default="intfloat/e5-mistral-7b-instruct",
        help="SeekrFlow embedding model for semantic-dupe",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size")
    parser.add_argument("--concurrency", type=int, default=10, help="Embedding API concurrency")
    args = parser.parse_args(argv)

    if args.min_answer_chars < 0:
        parser.error("--min-answer-chars must be >= 0")
    if args.dedupe_threshold <= 0:
        parser.error("--dedupe-threshold must be > 0")
    if args.batch_size <= 0:
        parser.error("--batch-size must be > 0")
    if args.concurrency <= 0:
        parser.error("--concurrency must be > 0")
    try:
        checks = parse_checks(args.checks)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        counts = run_flag(
            args.source,
            state_path=args.state,
            checks=checks,
            min_answer_chars=args.min_answer_chars,
            dedupe_threshold=args.dedupe_threshold,
            embed_model=args.embed_model,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
        )
    except PipelineStateError as exc:
        print(f"error: {exc}")
        return 1

    state_path = args.state or default_state_path(args.source.resolve())
    print(f"[flag] state: {state_path}")
    print(
        "[flag] flags added: "
        f"{counts['flags_added']:,} "
        f"(malformed={counts['malformed_json']:,}, "
        f"invalid_shape={counts['not_single_turn_system_user_assistant']:,}, "
        f"empty={counts['empty_answer']:,}, "
        f"short={counts['short_answer']:,}, "
        f"vague={counts['vague_phrase_candidate']:,}, "
        f"exact_duplicate={counts['exact_duplicate']:,}, "
        f"semantic_duplicate={counts['semantic_duplicate_candidate']:,})"
    )
    return 0
