from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from sf_aug_harness.state import (
    PipelineStateError,
    append_phase_run,
    default_state_path,
    load_or_create_state,
    row_id_for,
    save_state,
    utc_now_iso,
)

REPAIR_STEP_ORDER = ("short",)
REPAIR_STEP_ALIASES = {
    "short": "short",
    "short-answer": "short",
    "short_answer": "short",
}
IMPLEMENTED_REPAIR_STEPS: tuple[str, ...] = ("short",)
DEFAULT_REPAIR_MODEL = "openai/gpt-oss-120b"
DEFAULT_JUDGE_MODEL = "openai/gpt-oss-120b"


SHORT_DRAFTER_PROMPT = """You are repairing a synthetic training example whose assistant answer is too terse.

Question:
{question}

Original assistant answer:
{answer}

Rewrite the answer into a complete, natural training response without adding new facts.
Requirements:
- Preserve every factual token from the original answer, especially codes, sections, money amounts, percentages, yes/no stance, dates, and named entities.
- Do not introduce document citations, policy details, or explanations that are not already present in the original answer.
- If the original answer cannot be safely expanded, return the original answer unchanged.

Return strictly valid JSON:
{{"answer": "...", "reason": "..."}}"""


SHORT_JUDGE_PROMPT = """You are judging whether a repaired synthetic training answer is safe.

Question:
{question}

Original assistant answer:
{original_answer}

Proposed repaired answer:
{repaired_answer}

Pass only if the repaired answer:
- preserves the original answer's meaning,
- does not add unsupported facts,
- still directly answers the question,
- is at least as useful as the original as a training target.

Return strictly valid JSON:
{{"verdict": "pass" or "fail", "reason": "...", "added_facts": ["..."]}}"""


def parse_repair_steps(raw: str) -> tuple[str, ...]:
    pieces = [piece.strip().lower() for piece in raw.split(",")]
    if not pieces or any(not piece for piece in pieces):
        raise ValueError("--steps must be a comma-separated repair step list")
    unknown = [piece for piece in pieces if piece not in REPAIR_STEP_ALIASES]
    if unknown:
        raise ValueError(
            f"unknown --steps value(s): {', '.join(unknown)}; allowed: {', '.join(REPAIR_STEP_ORDER)}"
        )
    requested = {REPAIR_STEP_ALIASES[piece] for piece in pieces}
    return tuple(step for step in REPAIR_STEP_ORDER if step in requested)


def _has_flag(entry: dict[str, Any] | None, flag_type: str) -> bool:
    if entry is None:
        return False
    flags = entry.get("flags", [])
    return isinstance(flags, list) and any(
        isinstance(flag, dict) and flag.get("type") == flag_type for flag in flags
    )


def _has_accepted_repair(entry: dict[str, Any] | None, repair_type: str) -> bool:
    if entry is None:
        return False
    repairs = entry.get("repairs", [])
    return isinstance(repairs, list) and any(
        isinstance(repair, dict)
        and repair.get("type") == repair_type
        and repair.get("status") == "accepted"
        for repair in repairs
    )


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
        and isinstance(messages[1].get("content"), str)
        and isinstance(messages[2].get("content"), str)
    ):
        return messages
    return None


def _extract_json_content(resp: Any) -> dict[str, Any]:
    content = resp.choices[0].message.content or ""
    payload = json.loads(content)
    if not isinstance(payload, dict):
        raise ValueError("model returned non-object JSON")
    return payload


async def _call_json(
    client: Any,
    *,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    resp = await client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return _extract_json_content(resp)


def _mechanical_short_guard(original_answer: str, repaired_answer: str) -> tuple[bool, str]:
    original = original_answer.strip()
    repaired = repaired_answer.strip()
    if not repaired:
        return False, "repaired answer is empty"
    if len(repaired) < len(original):
        return False, "repaired answer is shorter than original answer"
    return True, "mechanical guard passed"


async def _repair_short_one(
    client: Any,
    *,
    question: str,
    answer: str,
    repair_model: str,
    judge_model: str,
) -> dict[str, Any]:
    draft_prompt = SHORT_DRAFTER_PROMPT.format(question=question, answer=answer)
    draft_payload = await _call_json(
        client,
        model=repair_model,
        prompt=draft_prompt,
        temperature=0.2,
        max_tokens=1000,
    )
    repaired_answer = str(draft_payload.get("answer", "")).strip()
    draft_reason = str(draft_payload.get("reason", "")).strip()
    guard_ok, guard_reason = _mechanical_short_guard(answer, repaired_answer)
    if not guard_ok:
        return {
            "type": "short_answer",
            "status": "rejected",
            "original_answer": answer,
            "repaired_answer": repaired_answer,
            "draft_reason": draft_reason,
            "judge": {
                "verdict": "fail",
                "reason": guard_reason,
                "added_facts": [],
                "mechanical": True,
            },
        }

    judge_prompt = SHORT_JUDGE_PROMPT.format(
        question=question,
        original_answer=answer,
        repaired_answer=repaired_answer,
    )
    judge_payload = await _call_json(
        client,
        model=judge_model,
        prompt=judge_prompt,
        temperature=0.0,
        max_tokens=1000,
    )
    verdict = str(judge_payload.get("verdict", "")).strip().lower()
    status = "accepted" if verdict == "pass" else "rejected"
    return {
        "type": "short_answer",
        "status": status,
        "original_answer": answer,
        "repaired_answer": repaired_answer,
        "draft_reason": draft_reason,
        "judge": {
            "verdict": verdict or "fail",
            "reason": str(judge_payload.get("reason", "")).strip(),
            "added_facts": judge_payload.get("added_facts", []),
            "mechanical": False,
        },
    }


async def _repair_short_rows(
    client: Any,
    rows: list[dict[str, Any]],
    *,
    repair_model: str,
    judge_model: str,
    concurrency: int,
) -> list[tuple[str, dict[str, Any]]]:
    sem = asyncio.Semaphore(concurrency)

    async def _run(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        async with sem:
            try:
                repair = await _repair_short_one(
                    client,
                    question=row["question"],
                    answer=row["answer"],
                    repair_model=repair_model,
                    judge_model=judge_model,
                )
            except Exception as exc:
                repair = {
                    "type": "short_answer",
                    "status": "error",
                    "original_answer": row["answer"],
                    "repaired_answer": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            return row["row_id"], repair

    return await asyncio.gather(*(_run(row) for row in rows))


def _make_async_client():
    from seekrai import AsyncSeekrFlow

    api_key = os.environ.get("SEEKR_API_KEY")
    if not api_key:
        raise PipelineStateError("SEEKR_API_KEY is required for repair --steps short")
    return AsyncSeekrFlow(api_key=api_key)


def run_repair(
    source_path: Path,
    *,
    state_path: Path | None = None,
    steps: tuple[str, ...],
    repair_model: str = DEFAULT_REPAIR_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    concurrency: int = 5,
    async_client: Any | None = None,
) -> dict[str, int]:
    unsupported = [step for step in steps if step not in IMPLEMENTED_REPAIR_STEPS]
    if unsupported:
        raise PipelineStateError(f"repair step(s) not implemented yet: {', '.join(unsupported)}")
    if not steps:
        raise PipelineStateError("no repair steps requested")
    if concurrency <= 0:
        raise PipelineStateError("concurrency must be > 0")

    source_path = source_path.resolve()
    state_path = state_path or default_state_path(source_path)
    started_at = utc_now_iso()
    state = load_or_create_state(source_path, state_path)
    rows_state = state.get("rows", {})
    if not isinstance(rows_state, dict):
        raise PipelineStateError("pipeline state rows must be an object")

    short_rows: list[dict[str, Any]] = []
    if "short" in steps:
        with source_path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    row = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                row_id = row_id_for(line_number, row)
                entry = rows_state.get(row_id)
                if not isinstance(entry, dict):
                    continue
                if not _has_flag(entry, "short_answer"):
                    continue
                if _has_accepted_repair(entry, "short_answer"):
                    continue
                messages = _single_turn_messages(row)
                if messages is None:
                    continue
                short_rows.append(
                    {
                        "row_id": row_id,
                        "question": messages[1]["content"],
                        "answer": messages[2]["content"],
                    }
                )

    counts = {
        "rows_seen": len(rows_state),
        "repair_attempts": 0,
        "repairs_accepted": 0,
        "repairs_rejected": 0,
        "repairs_error": 0,
        "short_candidates": len(short_rows),
    }
    if short_rows:
        client = async_client or _make_async_client()
        results = asyncio.run(
            _repair_short_rows(
                client,
                short_rows,
                repair_model=repair_model,
                judge_model=judge_model,
                concurrency=concurrency,
            )
        )
        for row_id, repair in results:
            entry = rows_state.get(row_id)
            if not isinstance(entry, dict):
                continue
            entry.setdefault("repairs", []).append(repair)
            counts["repair_attempts"] += 1
            if repair.get("status") == "accepted":
                counts["repairs_accepted"] += 1
            elif repair.get("status") == "error":
                counts["repairs_error"] += 1
            else:
                counts["repairs_rejected"] += 1

    append_phase_run(
        state,
        phase="repair",
        started_at=started_at,
        config={
            "steps": list(steps),
            "repair_model": repair_model,
            "judge_model": judge_model,
            "concurrency": concurrency,
        },
        counts=counts,
    )
    save_state(state_path, state)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Attempt requested repairs and record repair metadata."
    )
    parser.add_argument("source", type=Path, help="Path to source alignment JSONL")
    parser.add_argument("--state", type=Path, default=None, help="Pipeline state JSON path")
    parser.add_argument("--steps", required=True, help="Comma-separated repair steps: short")
    parser.add_argument(
        "--repair-model", default=DEFAULT_REPAIR_MODEL, help="Drafter model for repair"
    )
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="Judge model for repair")
    parser.add_argument("--concurrency", type=int, default=5, help="Max concurrent repairs")
    args = parser.parse_args(argv)

    try:
        steps = parse_repair_steps(args.steps)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        counts = run_repair(
            args.source,
            state_path=args.state,
            steps=steps,
            repair_model=args.repair_model,
            judge_model=args.judge_model,
            concurrency=args.concurrency,
        )
    except PipelineStateError as exc:
        print(f"error: {exc}")
        return 1

    state_path = args.state or default_state_path(args.source.resolve())
    print(f"[repair] state: {state_path}")
    print(
        "[repair] attempts: "
        f"{counts['repair_attempts']:,}, "
        f"accepted={counts['repairs_accepted']:,}, "
        f"rejected={counts['repairs_rejected']:,}, "
        f"errors={counts['repairs_error']:,}"
    )
    return 0
