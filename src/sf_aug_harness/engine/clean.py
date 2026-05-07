"""Clean a parquet or JSONL training dataset.

Drops:
- Malformed JSON lines
- Multi-turn/non-canonical rows (only single-turn `[system, user, assistant]` rows survive)
- Short answers (assistant content < MIN_ANSWER_LENGTH characters, unless disabled)
- Vague answers (assistant content matching any of VAGUE_PHRASES, case-insensitive, unless disabled)

Two entry points share the same filtering rules:
- `clean()` — parquet in / parquet out.
- `clean_jsonl()` — JSONL in / JSONL out.

Both reuse `is_vague`, `MIN_ANSWER_LENGTH`, and `VAGUE_PHRASES`.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

MIN_ANSWER_LENGTH = 25

VAGUE_PHRASES = [
    "not provided",
    "not specified",
    "specific details are not",
    "does not specify",
    "not explicitly",
    "not mentioned",
    "no specific",
    "cannot be determined",
    "is not clear",
    "are not clear",
    "is unclear",
    "not available in the provided",
    "does not include",
    "does not contain",
    "not included in the provided",
]


def is_vague(answer: str) -> bool:
    answer_lower = answer.lower()
    return any(phrase in answer_lower for phrase in VAGUE_PHRASES)


@dataclass
class CleanStats:
    """Counts and sample dropped items from `clean_jsonl()`."""

    n_original: int = 0
    n_malformed_dropped: int = 0
    n_multi_turn_dropped: int = 0
    n_short_dropped: int = 0
    n_vague_dropped: int = 0
    n_after_clean: int = 0
    sample_malformed: list[dict] = field(default_factory=list)
    sample_not_single_turn: list[dict] = field(default_factory=list)
    sample_short: list[dict] = field(default_factory=list)  # up to 5: {"answer", "length"}
    sample_vague: list[dict] = field(default_factory=list)  # up to 5: {"answer", "matched_phrase"}

    @property
    def n_removed(self) -> int:
        return (
            self.n_malformed_dropped
            + self.n_multi_turn_dropped
            + self.n_short_dropped
            + self.n_vague_dropped
        )

    @property
    def reason_counts(self) -> dict[str, int]:
        return {
            "malformed_json": self.n_malformed_dropped,
            "not_single_turn_system_user_assistant": self.n_multi_turn_dropped,
            "assistant_too_short": self.n_short_dropped,
            "assistant_vague_phrase": self.n_vague_dropped,
        }

    @property
    def reason_samples(self) -> dict[str, list[dict]]:
        return {
            "malformed_json": self.sample_malformed,
            "not_single_turn_system_user_assistant": self.sample_not_single_turn,
            "assistant_too_short": self.sample_short,
            "assistant_vague_phrase": self.sample_vague,
        }


def _matched_vague_phrase(answer: str) -> str | None:
    answer_lower = answer.lower()
    for phrase in VAGUE_PHRASES:
        if phrase in answer_lower:
            return phrase
    return None


def _truncate(text: str, n: int = 200) -> str:
    return text if len(text) <= n else text[:n] + "…"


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


def _is_single_turn_system_user_assistant(messages: object) -> bool:
    return (
        isinstance(messages, list)
        and len(messages) == 3
        and all(isinstance(message, dict) for message in messages)
        and messages[0].get("role") == "system"
        and messages[1].get("role") == "user"
        and messages[2].get("role") == "assistant"
        and isinstance(messages[0].get("content"), str)
        and isinstance(messages[1].get("content"), str)
        and isinstance(messages[2].get("content"), str)
    )


def clean_jsonl(
    input_path: Path,
    output_path: Path,
    *,
    min_answer_chars: int = MIN_ANSWER_LENGTH,
    disable_short_filter: bool = False,
    disable_vague_filter: bool = False,
) -> CleanStats:
    """Filter a JSONL training file: single-turn only, drop short, drop vague.

    Reads `input_path` line by line. Writes only kept rows to `output_path` via
    an atomic temp-file rename. Returns a `CleanStats` summary including up to
    5 sample dropped items per category for spot-checking.

    Schema requirements per row:
        {"messages": [
            {"role": "system",    "content": str},
            {"role": "user",      "content": str},
            {"role": "assistant", "content": str},
        ]}

    Rows whose `messages` list is not exactly that 3-message [system, user,
    assistant] shape are counted as `n_multi_turn_dropped` (also covers
    "missing system" / "two-user" / etc. — anything that's not the canonical
    single-turn shape).
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    stats = CleanStats()

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with (
            input_path.open("r", encoding="utf-8") as fin,
            tmp_path.open("w", encoding="utf-8") as fout,
        ):
            for line_number, line in enumerate(fin, start=1):
                line = line.strip()
                if not line:
                    continue
                stats.n_original += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    stats.n_malformed_dropped += 1
                    if len(stats.sample_malformed) < 5:
                        stats.sample_malformed.append(
                            {
                                "line_number": line_number,
                                "error": exc.msg,
                                "line": _truncate(line),
                            }
                        )
                    logger.warning("skipping malformed JSON line")
                    continue

                messages = row.get("messages", []) if isinstance(row, dict) else None

                if not _is_single_turn_system_user_assistant(messages):
                    stats.n_multi_turn_dropped += 1
                    if len(stats.sample_not_single_turn) < 5:
                        stats.sample_not_single_turn.append(
                            {
                                "line_number": line_number,
                                "row_type": type(row).__name__,
                                "roles": _message_roles(messages),
                            }
                        )
                    continue

                answer = messages[2].get("content", "")

                if not disable_short_filter and len(answer) < min_answer_chars:
                    stats.n_short_dropped += 1
                    if len(stats.sample_short) < 5:
                        stats.sample_short.append(
                            {
                                "line_number": line_number,
                                "answer": _truncate(answer),
                                "length": len(answer),
                                "min_answer_chars": min_answer_chars,
                            }
                        )
                    continue

                matched = None if disable_vague_filter else _matched_vague_phrase(answer)
                if matched is not None:
                    stats.n_vague_dropped += 1
                    if len(stats.sample_vague) < 5:
                        stats.sample_vague.append(
                            {
                                "line_number": line_number,
                                "answer": _truncate(answer),
                                "matched_phrase": matched,
                            }
                        )
                    continue

                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats.n_after_clean += 1

        os.replace(tmp_path, output_path)
    except BaseException:
        # If anything goes wrong before/at the rename, clean up the .tmp file.
        tmp_path.unlink(missing_ok=True)
        raise
    logger.info(
        "clean_jsonl: %d → %d (malformed=%d, multi_turn=%d, short=%d, vague=%d)",
        stats.n_original,
        stats.n_after_clean,
        stats.n_malformed_dropped,
        stats.n_multi_turn_dropped,
        stats.n_short_dropped,
        stats.n_vague_dropped,
    )
    return stats


def clean(input_path: str, output_path: str | None = None) -> None:
    """Existing parquet entry point. Preserved verbatim for back-compat."""
    if output_path is None:
        p = Path(input_path)
        output_path = str(p.with_stem(p.stem + "-cleaned"))

    table = pq.read_table(input_path)
    col = table.column("messages")
    total = table.num_rows

    kept = []
    removed_short = 0
    removed_vague = 0

    for i in range(total):
        msgs = col[i].as_py()
        answer = msgs[2]["content"]

        if len(answer) < MIN_ANSWER_LENGTH:
            removed_short += 1
            continue
        if is_vague(answer):
            removed_vague += 1
            continue

        kept.append(col[i])

    logger.info("Total rows: %d", total)
    logger.info("Removed short (<%d chars): %d", MIN_ANSWER_LENGTH, removed_short)
    logger.info("Removed vague: %d", removed_vague)
    logger.info("Kept: %d (%.1f%%)", len(kept), len(kept) / total * 100)

    cleaned_col = pa.chunked_array([pa.array(kept, type=col.chunk(0).type)])
    cleaned_table = pa.table({"messages": cleaned_col})
    pq.write_table(cleaned_table, output_path)
    logger.info("Saved cleaned dataset to %s", output_path)


if __name__ == "__main__":
    input_file = (
        sys.argv[1] if len(sys.argv) > 1 else "data/combined-qa-pairs-20260422043646.parquet"
    )
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    clean(input_file, output_file)
