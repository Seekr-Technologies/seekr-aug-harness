from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

from sf_aug_harness.state import (
    PipelineStateError,
    append_phase_run,
    default_state_path,
    load_or_create_state,
    save_state,
    utc_now_iso,
)


def _is_chat_messages(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) >= 2
        and all(
            isinstance(message, dict)
            and isinstance(message.get("role"), str)
            and isinstance(message.get("content"), str)
            for message in value
        )
    )


def _load_mixin_rows(mixin_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with mixin_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise PipelineStateError(
                    f"mixin row {line_number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(row, dict) or not _is_chat_messages(row.get("messages")):
                raise PipelineStateError(
                    f"mixin row {line_number}: expected object with chat messages"
                )
            rows.append(row)
    if not rows:
        raise PipelineStateError(f"mixin file contains no rows: {mixin_path}")
    return rows


def _sample_rows(
    rows: list[dict[str, Any]],
    *,
    base_count: int,
    ratio: float | None,
    max_rows: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    target = len(rows)
    if ratio is not None:
        target = min(target, math.ceil(base_count * ratio))
    if max_rows is not None:
        target = min(target, max_rows)
    target = max(0, target)
    if target >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(rows)), target))
    return [rows[index] for index in indices]


def run_mixin(
    source_path: Path,
    *,
    state_path: Path | None = None,
    mixin_path: Path,
    ratio: float | None = None,
    max_rows: int | None = None,
    seed: int = 13,
) -> dict[str, int]:
    if ratio is not None and ratio < 0:
        raise PipelineStateError("ratio must be >= 0")
    if max_rows is not None and max_rows < 0:
        raise PipelineStateError("max_rows must be >= 0")

    source_path = source_path.resolve()
    mixin_path = mixin_path.resolve()
    state_path = state_path or default_state_path(source_path)
    started_at = utc_now_iso()
    state = load_or_create_state(source_path, state_path)
    source = state.get("source", {})
    base_count = int(source.get("row_count", 0)) if isinstance(source, dict) else 0
    rows = _load_mixin_rows(mixin_path)
    selected = _sample_rows(
        rows,
        base_count=base_count,
        ratio=ratio,
        max_rows=max_rows,
        seed=seed,
    )

    additions = state.setdefault("additions", [])
    if not isinstance(additions, list):
        raise PipelineStateError("pipeline state additions must be a list")
    mixin_key = str(mixin_path)
    additions[:] = [
        addition
        for addition in additions
        if not (
            isinstance(addition, dict)
            and addition.get("source") == "mixin"
            and isinstance(addition.get("provenance"), dict)
            and addition["provenance"].get("path") == mixin_key
        )
    ]

    for index, row in enumerate(selected, start=1):
        additions.append(
            {
                "id": f"mixin_{index:06d}",
                "source": "mixin",
                "state": "active",
                "messages": row["messages"],
                "provenance": {
                    "kind": "local_jsonl",
                    "path": mixin_key,
                    "sample_seed": seed,
                    "ratio": ratio,
                    "max_rows": max_rows,
                },
            }
        )

    counts = {
        "mixin_rows_seen": len(rows),
        "mixin_rows_selected": len(selected),
        "additions_total": len(additions),
    }
    append_phase_run(
        state,
        phase="mixin",
        started_at=started_at,
        config={
            "mixin_path": mixin_key,
            "ratio": ratio,
            "max_rows": max_rows,
            "seed": seed,
        },
        counts=counts,
    )
    save_state(state_path, state)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Add external behavior examples to pipeline state."
    )
    parser.add_argument("source", type=Path, help="Path to source alignment JSONL")
    parser.add_argument("--state", type=Path, default=None, help="Pipeline state JSON path")
    parser.add_argument(
        "--mixin", type=Path, required=True, help="Local JSONL chat examples to mix in"
    )
    parser.add_argument(
        "--ratio", type=float, default=None, help="Max mixin rows as source-row ratio"
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Max mixin rows to add")
    parser.add_argument("--seed", type=int, default=13, help="Deterministic sampling seed")
    args = parser.parse_args(argv)

    try:
        counts = run_mixin(
            args.source,
            state_path=args.state,
            mixin_path=args.mixin,
            ratio=args.ratio,
            max_rows=args.max_rows,
            seed=args.seed,
        )
    except PipelineStateError as exc:
        print(f"error: {exc}")
        return 1

    state_path = args.state or default_state_path(args.source.resolve())
    print(f"[mixin] state: {state_path}")
    print(
        "[mixin] additions: "
        f"{counts['mixin_rows_selected']:,}/{counts['mixin_rows_seen']:,} selected"
    )
    return 0
