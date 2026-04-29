"""Clean a parquet or JSONL training dataset.

Drops:
- Multi-turn rows (only single-turn `[system, user, assistant]` rows survive)
- Short answers (assistant content < MIN_ANSWER_LENGTH characters)
- Vague answers (assistant content matching any of VAGUE_PHRASES, case-insensitive)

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

MIN_ANSWER_LENGTH = 80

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
    n_multi_turn_dropped: int = 0
    n_short_dropped: int = 0
    n_vague_dropped: int = 0
    n_after_clean: int = 0
    sample_short: list[dict] = field(default_factory=list)  # up to 5: {"answer", "length"}
    sample_vague: list[dict] = field(default_factory=list)  # up to 5: {"answer", "matched_phrase"}


def _matched_vague_phrase(answer: str) -> str | None:
    answer_lower = answer.lower()
    for phrase in VAGUE_PHRASES:
        if phrase in answer_lower:
            return phrase
    return None


def _truncate(text: str, n: int = 200) -> str:
    return text if len(text) <= n else text[:n] + "…"


def clean_jsonl(input_path: Path, output_path: Path) -> CleanStats:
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
        with input_path.open("r", encoding="utf-8") as fin, tmp_path.open("w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("skipping malformed JSON line")
                    continue

                messages = row.get("messages", [])
                stats.n_original += 1

                if (
                    len(messages) != 3
                    or messages[0].get("role") != "system"
                    or messages[1].get("role") != "user"
                    or messages[2].get("role") != "assistant"
                ):
                    stats.n_multi_turn_dropped += 1
                    continue

                answer = messages[2].get("content", "")

                if len(answer) < MIN_ANSWER_LENGTH:
                    stats.n_short_dropped += 1
                    if len(stats.sample_short) < 5:
                        stats.sample_short.append({"answer": _truncate(answer), "length": len(answer)})
                    continue

                matched = _matched_vague_phrase(answer)
                if matched is not None:
                    stats.n_vague_dropped += 1
                    if len(stats.sample_vague) < 5:
                        stats.sample_vague.append({"answer": _truncate(answer), "matched_phrase": matched})
                    continue

                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats.n_after_clean += 1

        os.replace(tmp_path, output_path)
    except BaseException:
        # If anything goes wrong before/at the rename, clean up the .tmp file.
        tmp_path.unlink(missing_ok=True)
        raise
    logger.info(
        "clean_jsonl: %d → %d (multi_turn=%d, short=%d, vague=%d)",
        stats.n_original, stats.n_after_clean,
        stats.n_multi_turn_dropped, stats.n_short_dropped, stats.n_vague_dropped,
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
    input_file = sys.argv[1] if len(sys.argv) > 1 else "data/combined-qa-pairs-20260422043646.parquet"
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    clean(input_file, output_file)
