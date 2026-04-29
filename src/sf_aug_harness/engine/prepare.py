"""Run the v2 data-prep pipeline (clean + dedup + system-prompt rewrite) standalone.

Prepares a training dataset once so the cleaned, deduplicated result can be
reused across augmentation and fine-tuning runs.

Usage:
    uv run python -m sf_aug_harness.engine.prepare training_data/<source>.jsonl

Options:
    --threshold       Cosine similarity threshold for dedup (default 0.92)
    --embed-model     SeekrFlow embedding model (default intfloat/e5-mistral-7b-instruct)
    --batch-size      Embedding batch size (default 64)
    --concurrency     Async semaphore for embedding calls (default 10)
    --skip-rewrite    Don't rewrite system prompts (use when input is already rewritten)

Outputs (alongside the source file):
    <source-stem>-cleaned-deduped-<hash>.jsonl
    <source-stem>-cleaned-deduped-<hash>.report.json

The hash is content-addressed: same input + same threshold + same model →
same hash → same filename.

Requires SEEKR_API_KEY in the environment.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from sf_aug_harness.engine.clean import MIN_ANSWER_LENGTH, VAGUE_PHRASES, clean_jsonl
from sf_aug_harness.engine.dedupe import dedupe_via_embeddings
from sf_aug_harness.engine.runtime_paths import cache_dir
from sf_aug_harness.engine.system_prompt import NEW_SYSTEM_PROMPT, rewrite_system_prompts_jsonl


def _content_hash(source_path: Path, threshold: float, model: str, system_prompt_marker: str) -> str:
    """Hash source bytes + dedup config + system-prompt marker so cached output
    is keyed correctly. `system_prompt_marker` is the user's explicit prompt
    if given, or the literal "<auto>" sentinel for auto-generation (which is
    deterministic given identical source bytes)."""
    h = hashlib.sha256()
    with source_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    h.update(f"|{threshold}|{model}|sp={system_prompt_marker}".encode())
    return h.hexdigest()[:16]


def _read_first_system_message(source_path: Path) -> str | None:
    """Return the first row's messages[0].content if it's a system message, else None."""
    with source_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            messages = row.get("messages", [])
            if messages and messages[0].get("role") == "system":
                return messages[0].get("content")
            return None
    return None


def _auto_generate_system_prompt(source_path: Path, client) -> str:
    """Read the input's first system message and feed it to seekrai's
    generate_system_prompt() as instructions. Raises if the source has no
    system message in row 0."""
    instructions = _read_first_system_message(source_path)
    if instructions is None:
        raise RuntimeError(
            f"--system-prompt not provided and {source_path} has no system "
            f"message in its first row to auto-generate from."
        )
    resp = client.data_jobs.generate_system_prompt(instructions=instructions)
    return resp.system_prompt


def _build_qa_strings(jsonl_path: Path) -> list[str]:
    """Concatenate question + ' ' + answer per row for embedding."""
    out = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            msgs = row["messages"]
            q = msgs[1]["content"]
            a = msgs[2]["content"]
            out.append(f"{q} {a}")
    return out


def _write_subset(input_path: Path, output_path: Path, keep_indices: list[int]) -> None:
    """Stream input, write rows whose index is in keep_indices, atomic rename."""
    keep = set(keep_indices)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with input_path.open("r", encoding="utf-8") as fin, tmp.open("w", encoding="utf-8") as fout:
            i = 0
            for line in fin:
                if not line.strip():
                    continue
                if i in keep:
                    fout.write(line)
                i += 1
        os.replace(tmp, output_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _build_report(
    source_path: Path,
    output_path: Path,
    h: str,
    clean_stats,
    dedupe_stats,
    n_rewritten: int,
    threshold: float,
    embed_model: str,
    qa_strings: list[str],
) -> dict:
    return {
        "source_path": str(source_path),
        "output_path": str(output_path),
        "cache_hash": h,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "min_answer_length": MIN_ANSWER_LENGTH,
            "vague_phrases_count": len(VAGUE_PHRASES),
            "dedupe_threshold": threshold,
            "embed_model": embed_model,
        },
        "counts": {
            "original": clean_stats.n_original,
            "after_single_turn_filter": clean_stats.n_original - clean_stats.n_multi_turn_dropped,
            "after_short_filter": clean_stats.n_original - clean_stats.n_multi_turn_dropped - clean_stats.n_short_dropped,
            "after_vague_filter": clean_stats.n_after_clean,
            "after_dedup": dedupe_stats.n_kept,
            "final": dedupe_stats.n_kept,
        },
        "dropped": {
            "multi_turn": clean_stats.n_multi_turn_dropped,
            "short_answers": clean_stats.n_short_dropped,
            "vague_answers": clean_stats.n_vague_dropped,
            "duplicates": dedupe_stats.n_dropped,
        },
        "system_prompts_rewritten": n_rewritten,
        "samples": {
            "short_dropped": clean_stats.sample_short,
            "vague_dropped": clean_stats.sample_vague,
            "duplicates_dropped": [
                {
                    **s,
                    "kept_question": qa_strings[s["kept_idx"]][:200],
                    "dropped_question": qa_strings[s["dropped_idx"]][:200],
                }
                for s in dedupe_stats.sample_dropped
            ],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Path to source JSONL training file")
    parser.add_argument("--threshold", type=float, default=0.92,
                        help="Cosine similarity threshold for dedup (default 0.92)")
    parser.add_argument("--embed-model", default="intfloat/e5-mistral-7b-instruct",
                        help="SeekrFlow embedding model")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Embedding batch size")
    parser.add_argument("--concurrency", type=int, default=10,
                        help="Async semaphore on embedding calls")
    parser.add_argument("--skip-rewrite", action="store_true",
                        help="Skip the system-prompt rewrite step (use when input already has it)")
    parser.add_argument("--system-prompt", default=None,
                        help="System prompt to apply during rewrite. If not provided, "
                             "auto-generated via seekrai's generate_system_prompt() using "
                             "the input's first messages[0].content as instructions.")
    args = parser.parse_args()

    source_path: Path = args.source.resolve()
    if not source_path.exists():
        print(f"error: source file not found: {source_path}", file=sys.stderr)
        return 1

    if "SEEKR_API_KEY" not in os.environ:
        print("error: SEEKR_API_KEY not set in environment", file=sys.stderr)
        return 1

    # Marker used to key the cache: the user-provided prompt verbatim, or the
    # "<auto>" sentinel (auto-gen is deterministic given the same source bytes).
    sp_marker = args.system_prompt if args.system_prompt is not None else "<auto>"
    if args.skip_rewrite:
        sp_marker = "<skip>"
    h = _content_hash(source_path, args.threshold, args.embed_model, sp_marker)
    prepared_path = source_path.with_name(f"{source_path.stem}-cleaned-deduped-{h}.jsonl")
    report_path = prepared_path.with_suffix(".report.json")

    if prepared_path.exists():
        print(f"[data-prep] cache hit; {prepared_path.name} already exists")
        if report_path.exists():
            print(f"[data-prep] see {report_path.name} for prior cleanup details")
        print(f"[data-prep] nothing to do.")
        return 0

    # Lazily import the SDK so help/--version work without network
    from seekrai import AsyncSeekrFlow

    print(f"[data-prep] cache miss; running pipeline → {prepared_path.name}")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        tmp_clean = tmp / "step1.jsonl"
        tmp_dedup = tmp / "step2.jsonl"

        clean_stats = clean_jsonl(source_path, tmp_clean)
        print(f"[data-prep] filter+short+vague: "
              f"{clean_stats.n_original} → {clean_stats.n_after_clean} "
              f"(multi_turn={clean_stats.n_multi_turn_dropped}, "
              f"short={clean_stats.n_short_dropped}, "
              f"vague={clean_stats.n_vague_dropped})")

        qa_strings = _build_qa_strings(tmp_clean)
        async_client = AsyncSeekrFlow(api_key=os.environ["SEEKR_API_KEY"])

        async def _run_dedupe():
            return await dedupe_via_embeddings(
                qa_strings, async_client,
                model=args.embed_model, threshold=args.threshold,
                batch_size=args.batch_size, concurrency=args.concurrency,
                checkpoint_path=cache_dir() / f"prepare-dedupe-{h}.pkl",
            )

        dedupe_stats = asyncio.run(_run_dedupe())
        print(f"[data-prep] embedding dedup:  "
              f"{dedupe_stats.n_input} → {dedupe_stats.n_kept} "
              f"(dropped {dedupe_stats.n_dropped} at threshold {args.threshold})")

        _write_subset(tmp_clean, tmp_dedup, dedupe_stats.keep_indices)

        if args.skip_rewrite:
            print(f"[data-prep] skipping system-prompt rewrite (--skip-rewrite)")
            os.replace(tmp_dedup, prepared_path)
            n_rewritten = 0
            resolved_prompt: str | None = None
        else:
            if args.system_prompt is not None:
                resolved_prompt = args.system_prompt
                print(f"[data-prep] rewrite system:   using --system-prompt ({len(resolved_prompt)} chars)")
            else:
                # Lazy import to avoid sync-client init when not needed
                from seekrai import SeekrFlow
                sync_client = SeekrFlow(api_key=os.environ["SEEKR_API_KEY"])
                resolved_prompt = _auto_generate_system_prompt(source_path, sync_client)
                print(f"[data-prep] rewrite system:   auto-generated via "
                      f"generate_system_prompt() ({len(resolved_prompt)} chars)")
            n_rewritten = rewrite_system_prompts_jsonl(
                tmp_dedup, prepared_path, system_prompt=resolved_prompt,
            )
            print(f"[data-prep] rewrite system:   rewrote {n_rewritten} system messages")

        report = _build_report(
            source_path, prepared_path, h,
            clean_stats, dedupe_stats, n_rewritten,
            args.threshold, args.embed_model, qa_strings,
        )
        report_tmp = report_path.with_suffix(".json.tmp")
        try:
            report_tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False))
            os.replace(report_tmp, report_path)
        except BaseException:
            report_tmp.unlink(missing_ok=True)
            raise

    final_rows = sum(1 for _ in prepared_path.open())
    print(f"[data-prep] wrote {prepared_path}")
    print(f"[data-prep] report: {report_path}")
    print(f"[data-prep] final row count: {final_rows:,}")
    print()
    print(f"To use this in the sweep notebook:")
    print(f"  PREPARED_DATA_PATH_OVERRIDE = Path({str(prepared_path)!r})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
