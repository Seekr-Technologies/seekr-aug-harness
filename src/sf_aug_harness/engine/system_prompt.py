"""Rewrite the system prompt in a JSONL training file.

Reads each JSONL line, replaces messages[0].content (when role == "system")
with NEW_SYSTEM_PROMPT, and writes the result. Rows without a system message
at messages[0] are passed through unchanged (no system message is added).

Two entry points:
- `rewrite_system_prompts_jsonl()` — programmatic; returns count rewritten.
- `__main__` CLI — preserved for back-compat with previous usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

NEW_SYSTEM_PROMPT = """You are a general-purpose assistant with deep expertise in California social benefit programs, including CalFresh, Medi-Cal, CalWORKs, LIHEAP, and WIC.

Given a question, provide a clear, precise, and reliable answer.

Questions may cover:
- Eligibility requirements
- Income limits
- Application processes
- Benefit amounts
- Renewals
- Cross-program interactions

They may include:
- Factual questions
- Scenario-based questions
- Edge cases and nuanced situations

Also handle general knowledge questions outside the benefits domain (e.g., history, science, geography, current events) with accurate and well-explained answers, demonstrating broad capabilities alongside specialized expertise.

For questions about social benefit programs in states other than California:
- Answer accurately and helpfully
- Note that your deepest expertise is in California programs"""


def rewrite_system_prompts_jsonl(
    input_path: Path,
    output_path: Path,
    system_prompt: str | None = None,
) -> int:
    """Replace messages[0].content with `system_prompt` (defaults to
    NEW_SYSTEM_PROMPT) for rows where messages[0].role == 'system'. Other rows
    pass through unchanged.

    Atomic write via tempfile + os.replace. Returns count of rows whose
    system message was rewritten.
    """
    if system_prompt is None:
        system_prompt = NEW_SYSTEM_PROMPT
    input_path = Path(input_path)
    output_path = Path(output_path)
    rewritten = 0

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with (
            input_path.open("r", encoding="utf-8") as fin,
            tmp_path.open("w", encoding="utf-8") as fout,
        ):
            for line in fin:
                line = line.rstrip("\n")
                if not line:
                    continue
                obj = json.loads(line)
                messages = obj.get("messages", [])
                if messages and messages[0].get("role") == "system":
                    messages[0]["content"] = system_prompt
                    rewritten += 1
                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return rewritten


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("training_data1.jsonl"),
        help="Path to source JSONL.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("training_data1.updated.jsonl"),
        help="Path to write rewritten JSONL.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite --input atomically (writes to --output then renames).",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"error: input not found: {args.input}", file=sys.stderr)
        return 1

    rewritten = rewrite_system_prompts_jsonl(args.input, args.output)
    print(f"rows rewritten: {rewritten}")

    if args.in_place:
        args.output.replace(args.input)
        print(f"replaced {args.input} in place")
    else:
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
