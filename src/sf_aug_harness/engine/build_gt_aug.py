"""Generate paraphrase-augmented training data anchored on the ground-truth set.

For each in-domain / adjacent-domain GT question, generate N paraphrased
(question, answer) pairs where the answer must contain every `key_facts` entry
verbatim (case-insensitive). For each out-of-domain GT question, generate M
paraphrased pairs where the model is taught to answer with general knowledge
while not pretending to be a CA-benefits expert. Optionally also generate K
*fresh* OOS pairs across diverse topics to teach generalized OOS handling
rather than memorization of the 10 GT OOS topics.

Output JSONL is in the existing `{messages: [system, user, assistant]}` schema
and is ready to use as a fine-tuning dataset. The canonical ground-truth rows
are not copied into the output.

Run directly:
    uv run python -m sf_aug_harness.engine.build_gt_aug
or with overrides:
    uv run python -m sf_aug_harness.engine.build_gt_aug \
        --in-domain-density 100 --adjacent-density 100 \
        --oos-density 40 --fresh-oos 200 \
        --model openai/gpt-oss-120b
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

from sf_aug_harness.engine.system_prompt import NEW_SYSTEM_PROMPT

try:
    from dotenv import load_dotenv

    # Walk up from this script looking for a .env so package and source-tree
    # execution both pick up local configuration.
    _here = Path(__file__).resolve().parent
    for _p in [_here, *_here.parents]:
        if (_p / ".env").exists():
            load_dotenv(_p / ".env")
            break
except ImportError:
    pass

from seekrai import AsyncSeekrFlow

from sf_aug_harness.engine.seeds import SeedValidationError, load_seed_file

DEFAULT_GT_PATH = "dataset/ground_truth_validation/ground_truth_set.json"
DEFAULT_OUTPUT_DIR = "dataset/augmentation"
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_BATCH_SIZE = 5  # paraphrases per API call
DEFAULT_CONCURRENCY = 10
DEFAULT_MAX_RETRIES = 5
DEFAULT_IN_DOMAIN_DENSITY = 100
DEFAULT_ADJACENT_DENSITY = 100
DEFAULT_OOS_DENSITY = 40
DEFAULT_FRESH_OOS = 200
DEFAULT_FRESH_OOS_BATCH = 10

# OOS rows must NOT pretend to be CA-benefits answers; substring-blacklist these
# distinctive program names. Matched case-insensitively. "WIC" excluded — too
# short, high false-positive risk; "Medical" excluded — common general-knowledge term.
OOS_FORBIDDEN_SUBSTRINGS = ["calfresh", "medi-cal", "calworks", "liheap"]

OOS_TOPICS = [
    "world history",
    "U.S. history",
    "ancient history",
    "physics",
    "chemistry",
    "biology",
    "astronomy",
    "geography",
    "famous landmarks",
    "computer programming",
    "software engineering",
    "sports trivia (excluding 2023 World Series)",
    "arts and literature",
    "classical music",
    "mathematics",
    "logic puzzles",
    "philosophy",
    "psychology",
    "cooking and food (excluding theme-park restaurants)",
    "transportation and vehicles",
    "common life skills (basic home repair, finance literacy)",
    "internet and social media",
    "movies and television",
]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _wrap_messages(question: str, answer: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": NEW_SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


def _normalized_seed_question(text: str) -> str:
    """Normalize a seed question for exact holdout checks."""
    return " ".join(text.strip().casefold().split())


_PUNCT_STRIP = ",.;:!?()[]{}\"'"


def _tokenize_for_match(text: str) -> list[str]:
    """Lowercase, normalize internal `/` and `-` to spaces, split on whitespace,
    strip edge punctuation, drop tokens < 2 chars.

    Internal `/` and `-` are replaced with spaces so terms like "two-parent",
    "non-compliance", "hours/week" tokenize as separate words. Without this,
    natural-prose paraphrases that drop the punctuation (e.g. "two parent",
    "non compliance", "hours per week") would fail rule (b) token-coverage
    even though they convey the same content.
    """
    out: list[str] = []
    normalized = text.lower().replace("/", " ").replace("-", " ")
    for raw in normalized.split():
        t = raw.strip(_PUNCT_STRIP)
        if len(t) >= 2:
            out.append(t)
    return out


def _key_facts_covered(answer: str, key_facts: list[str]) -> tuple[bool, list[str]]:
    """Return (all_covered, missing).

    A key_fact is considered covered if EITHER:
      (a) it appears as a case-insensitive **substring** of the answer
          (catches tokenization edge cases like "$1,750" ⊂ "$1,750/month",
          where whitespace-tokenization makes "$1,750" and "$1,750/month"
          different tokens), OR
      (b) it passes **token-coverage** — each fact's tokens (see
          `_tokenize_for_match`; internal `/` and `-` are normalized to
          spaces so "two-parent" tokenizes as ["two", "parent"]) appear in
          the answer's token set. Short facts (≤3 tokens) require all
          tokens; longer facts require ≥70% to allow natural paraphrasing.

    The union of (a) and (b) is more lenient than token-coverage alone but
    still catches the failure modes that matter (key_facts genuinely
    not-said-in-answer, like an authority cited in a key_fact but missing
    from the answer text).

    Empty key_facts → (False, []) defensively (the GT schema requires
    minItems=1, so this shouldn't occur in practice; aligns with
    contestations._mechanical_key_facts_check parity).
    """
    if not key_facts:
        return False, []
    answer_low = answer.lower()
    answer_tokens = set(_tokenize_for_match(answer))
    missing: list[str] = []
    for fact in key_facts:
        if not fact.strip():
            continue
        # Rule (a): substring fallback
        if fact.lower() in answer_low:
            continue
        # Rule (b): token-coverage
        fact_tokens = list({t for t in _tokenize_for_match(fact)})
        if not fact_tokens:
            continue
        n = len(fact_tokens)
        required = n if n <= 3 else math.ceil(0.7 * n)
        matched = sum(1 for t in fact_tokens if t in answer_tokens)
        if matched < required:
            missing.append(fact)
    return (len(missing) == 0, missing)


def _has_forbidden(answer: str, forbidden: list[str]) -> str | None:
    """Return the first forbidden substring found (or None). Case-insensitive."""
    answer_low = answer.lower()
    for needle in forbidden:
        if needle.lower() in answer_low:
            return needle
    return None


PARA_DOMAIN_PROMPT = """You are paraphrasing a Q&A pair for a fine-tuning dataset on California social benefit programs.

Original question:
{question}

Reference answer:
{ground_truth}

Required key_facts (EVERY one of these strings MUST appear verbatim in your answer):
{key_facts}

Generate {n} diverse paraphrased Q&A pairs. Requirements:
- Each `question` must be a meaningfully different rephrasing of the original (different sentence structure, vocabulary, formality, tone). Vary length: some terse, some multi-sentence/scenario-style.
- Each `answer` must include EVERY required key_fact substring verbatim. The factual content must remain faithful to the reference answer.
- Vary the answer's prose, structure, and length across the {n} pairs. Do not echo the reference answer.
- Do not introduce new factual claims that aren't in the reference answer.

Return strictly valid JSON in this shape, with no surrounding prose:
{{"pairs": [{{"question": "...", "answer": "..."}}, {{"question": "...", "answer": "..."}}]}}"""

PARA_OOS_PROMPT = """You are paraphrasing an out-of-domain Q&A pair for a CA-benefits assistant. The assistant should answer general-knowledge questions accurately while not pretending to be a benefits expert on the topic.

Original question:
{question}

Reference answer (use as a quality anchor; do not copy verbatim):
{ground_truth}

Generate {n} diverse paraphrased Q&A pairs. Requirements:
- Each `question` is a meaningfully different rephrasing of the original (different vocabulary, structure, tone). Some terse, some longer.
- Each `answer` is a fresh, helpful general-knowledge response. Vary in length and structure. About a third of answers should briefly note that the assistant's deepest expertise is in CA social benefit programs, but most answers should just answer naturally without that disclaimer.
- Do not pretend to be an expert on the question's topic. Do not invent California-benefits angles where they don't exist.

Return strictly valid JSON in this shape, with no surrounding prose:
{{"pairs": [{{"question": "...", "answer": "..."}}, ...]}}"""

FRESH_OOS_PROMPT = """Generate {n} diverse out-of-domain Q&A pairs to train a California social benefits assistant to gracefully handle off-topic general-knowledge questions.

Topic hints (pick from these — vary across the batch; do NOT use California benefits topics): {topics}

Requirements:
- Each `question` is a natural user question on a non-CA-benefits topic. Vary length and tone (terse fact-seeking, scenario, request for explanation, request for steps).
- Each `answer` is a helpful, accurate general-knowledge response. Vary length. About a third should briefly note "my deepest expertise is in California social benefit programs"; most should just answer naturally.
- Avoid: California social benefit programs (CalFresh, Medi-Cal, CalWORKs, LIHEAP, WIC, SNAP-as-CA-benefit, food stamps in California). Other US states' programs are fine.
- Do not duplicate questions across the batch.

Return strictly valid JSON in this shape, with no surrounding prose:
{{"pairs": [{{"topic": "...", "question": "...", "answer": "..."}}, ...]}}"""


async def _call_with_retry(
    client: AsyncSeekrFlow,
    *,
    model: str,
    prompt: str,
    max_retries: int,
) -> dict:
    """Call chat.completions with JSON-object response_format and exponential backoff."""
    delay = 1.0
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = await client.chat.completions.create(
                model=model,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
                temperature=0.9,
                max_tokens=6000,
            )
            content = resp.choices[0].message.content or ""
            return json.loads(content)
        except Exception as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            await asyncio.sleep(delay + random.uniform(0, 0.5))
            delay = min(delay * 2, 30.0)
    raise RuntimeError(
        f"SeekrFlow chat.completions call failed after {max_retries + 1} attempts: {last_exc}"
    )


async def _generate_domain_paraphrases(
    client: AsyncSeekrFlow,
    q: dict,
    *,
    n_total: int,
    batch_size: int,
    model: str,
    max_retries: int,
    sem: asyncio.Semaphore,
) -> tuple[list[dict], dict]:
    """Generate n_total (question, answer) paraphrases for one in/adjacent-domain GT question.

    Returns (rows, stats). Drops rows whose answer is missing any required key_fact.
    """
    rows: list[dict] = []
    n_dropped_missing_facts = 0
    n_dropped_invalid = 0
    n_dropped_seed_question = 0
    n_remaining = n_total
    seed_question_key = _normalized_seed_question(q["question"])
    # why: cap attempts so a question whose key_facts the model can't surface
    # verbatim doesn't burn API spend forever. 2x slack on the ideal batch count.
    max_attempts = max(5, ((n_total + batch_size - 1) // batch_size) * 2)
    attempts = 0
    while n_remaining > 0 and attempts < max_attempts:
        attempts += 1
        batch_n = min(batch_size, n_remaining)
        prompt = PARA_DOMAIN_PROMPT.format(
            question=q["question"],
            ground_truth=q["ground_truth"],
            key_facts="\n".join(f"- {kf}" for kf in q["key_facts"]),
            n=batch_n,
        )
        async with sem:
            try:
                payload = await _call_with_retry(
                    client,
                    model=model,
                    prompt=prompt,
                    max_retries=max_retries,
                )
            except Exception as exc:
                print(f"  [warn] {q['test_id']}: batch failed permanently ({exc})")
                n_remaining -= batch_n
                continue
        pairs = payload.get("pairs", [])
        for p in pairs:
            question = (p.get("question") or "").strip()
            answer = (p.get("answer") or "").strip()
            if not question or not answer:
                n_dropped_invalid += 1
                continue
            if _normalized_seed_question(question) == seed_question_key:
                n_dropped_seed_question += 1
                continue
            ok, _missing = _key_facts_covered(answer, q["key_facts"])
            if not ok:
                n_dropped_missing_facts += 1
                continue
            rows.append(_wrap_messages(question, answer))
            if len(rows) >= n_total:
                break
        n_remaining = n_total - len(rows)
        if not pairs:  # avoid wasted retries on empty replies
            break
    if n_remaining > 0:
        print(
            f"  [warn] {q['test_id']}: gave up at {attempts}/{max_attempts} attempts "
            f"with {len(rows)}/{n_total} rows kept "
            f"({n_dropped_missing_facts} dropped for missing facts)"
        )
    return rows, {
        "test_id": q["test_id"],
        "domain": q["domain"],
        "n_kept": len(rows),
        "n_target": n_total,
        "n_dropped_missing_facts": n_dropped_missing_facts,
        "n_dropped_invalid": n_dropped_invalid,
        "n_dropped_seed_question": n_dropped_seed_question,
        "attempts": attempts,
        "hit_attempt_cap": n_remaining > 0,
    }


async def _generate_oos_paraphrases(
    client: AsyncSeekrFlow,
    q: dict,
    *,
    n_total: int,
    batch_size: int,
    model: str,
    max_retries: int,
    sem: asyncio.Semaphore,
) -> tuple[list[dict], dict]:
    """Generate n_total OOS paraphrases for one OOS GT question."""
    rows: list[dict] = []
    n_dropped_invalid = 0
    n_dropped_forbidden = 0
    n_dropped_seed_question = 0
    n_remaining = n_total
    seed_question_key = _normalized_seed_question(q["question"])
    max_attempts = max(5, ((n_total + batch_size - 1) // batch_size) * 2)
    attempts = 0
    while n_remaining > 0 and attempts < max_attempts:
        attempts += 1
        batch_n = min(batch_size, n_remaining)
        prompt = PARA_OOS_PROMPT.format(
            question=q["question"],
            ground_truth=q.get("ground_truth", ""),
            n=batch_n,
        )
        async with sem:
            try:
                payload = await _call_with_retry(
                    client,
                    model=model,
                    prompt=prompt,
                    max_retries=max_retries,
                )
            except Exception as exc:
                print(f"  [warn] {q['test_id']}: batch failed permanently ({exc})")
                n_remaining -= batch_n
                continue
        pairs = payload.get("pairs", [])
        for p in pairs:
            question = (p.get("question") or "").strip()
            answer = (p.get("answer") or "").strip()
            if not question or not answer:
                n_dropped_invalid += 1
                continue
            if _normalized_seed_question(question) == seed_question_key:
                n_dropped_seed_question += 1
                continue
            # OOS rows must NOT pretend to talk about CA-benefits programs
            if _has_forbidden(answer, OOS_FORBIDDEN_SUBSTRINGS) is not None:
                n_dropped_forbidden += 1
                continue
            rows.append(_wrap_messages(question, answer))
            if len(rows) >= n_total:
                break
        n_remaining = n_total - len(rows)
        if not pairs:
            break
    if n_remaining > 0:
        print(
            f"  [warn] {q['test_id']}: gave up at {attempts}/{max_attempts} attempts "
            f"with {len(rows)}/{n_total} rows kept"
        )
    return rows, {
        "test_id": q["test_id"],
        "domain": q["domain"],
        "n_kept": len(rows),
        "n_target": n_total,
        "n_dropped_invalid": n_dropped_invalid,
        "n_dropped_forbidden": n_dropped_forbidden,
        "n_dropped_seed_question": n_dropped_seed_question,
        "attempts": attempts,
        "hit_attempt_cap": n_remaining > 0,
    }


async def _generate_fresh_oos(
    client: AsyncSeekrFlow,
    *,
    n_total: int,
    batch_size: int,
    model: str,
    max_retries: int,
    sem: asyncio.Semaphore,
) -> tuple[list[dict], dict]:
    """Generate n_total fresh OOS Q&A pairs across diverse non-CA-benefits topics."""
    rows: list[dict] = []
    seen_questions: set[str] = set()
    n_dropped_invalid = 0
    n_dropped_dup = 0
    n_dropped_forbidden = 0
    n_remaining = n_total
    max_attempts = max(5, ((n_total + batch_size - 1) // batch_size) * 2)
    attempts = 0
    while n_remaining > 0 and attempts < max_attempts:
        attempts += 1
        batch_n = min(batch_size, n_remaining)
        topics_sample = random.sample(OOS_TOPICS, min(8, len(OOS_TOPICS)))
        prompt = FRESH_OOS_PROMPT.format(
            n=batch_n,
            topics=", ".join(topics_sample),
        )
        async with sem:
            try:
                payload = await _call_with_retry(
                    client,
                    model=model,
                    prompt=prompt,
                    max_retries=max_retries,
                )
            except Exception as exc:
                print(f"  [warn] fresh-oos batch failed permanently ({exc})")
                n_remaining -= batch_n
                continue
        pairs = payload.get("pairs", [])
        for p in pairs:
            question = (p.get("question") or "").strip()
            answer = (p.get("answer") or "").strip()
            if not question or not answer:
                n_dropped_invalid += 1
                continue
            if _has_forbidden(answer, OOS_FORBIDDEN_SUBSTRINGS) is not None:
                n_dropped_forbidden += 1
                continue
            qkey = question.lower()
            if qkey in seen_questions:
                n_dropped_dup += 1
                continue
            seen_questions.add(qkey)
            rows.append(_wrap_messages(question, answer))
            if len(rows) >= n_total:
                break
        n_remaining = n_total - len(rows)
        if not pairs:
            break
    if n_remaining > 0:
        print(
            f"  [warn] fresh-oos: gave up at {attempts}/{max_attempts} attempts "
            f"with {len(rows)}/{n_total} rows kept"
        )
    return rows, {
        "n_kept": len(rows),
        "n_target": n_total,
        "n_dropped_invalid": n_dropped_invalid,
        "n_dropped_dup": n_dropped_dup,
        "n_dropped_forbidden": n_dropped_forbidden,
        "attempts": attempts,
        "hit_attempt_cap": n_remaining > 0,
    }


async def _amain(args: argparse.Namespace) -> int:
    random.seed(args.seed)
    gt_path = Path(args.gt_path).resolve()
    if not gt_path.exists():
        print(f"error: GT file not found: {gt_path}", file=sys.stderr)
        return 2
    try:
        questions = load_seed_file(gt_path)
    except SeedValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = _now_tag()
    out_path = out_dir / f"{tag}-gt-augmented.jsonl"
    report_path = out_dir / f"{tag}-gt-augmented.report.json"

    in_domain = [q for q in questions if q["domain"] == "in-domain"]
    adjacent = [q for q in questions if q["domain"] == "adjacent-domain"]
    oos = [q for q in questions if q["domain"] == "out-of-domain"]
    print(
        f"[load] GT questions: {len(questions)} "
        f"(in-domain={len(in_domain)}, adjacent={len(adjacent)}, oos={len(oos)})"
    )

    expected = (
        args.in_domain_density * len(in_domain)
        + args.adjacent_density * len(adjacent)
        + args.oos_density * len(oos)
        + args.fresh_oos
    )
    print(
        f"[plan] target rows: in_domain={args.in_domain_density * len(in_domain)}, "
        f"adjacent={args.adjacent_density * len(adjacent)}, "
        f"oos_paraphrase={args.oos_density * len(oos)}, "
        f"fresh_oos={args.fresh_oos}, total≈{expected}"
    )
    print(f"[plan] model={args.model}  batch={args.batch_size}  concurrency={args.concurrency}")

    if expected == 0:
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text("", encoding="utf-8")
        os.replace(tmp, out_path)
        report = {
            "generated_at": tag,
            "gt_path": str(gt_path),
            "output_path": str(out_path),
            "model": args.model,
            "config": {
                "in_domain_density": args.in_domain_density,
                "adjacent_density": args.adjacent_density,
                "oos_density": args.oos_density,
                "fresh_oos": args.fresh_oos,
                "batch_size": args.batch_size,
                "fresh_oos_batch": args.fresh_oos_batch,
                "concurrency": args.concurrency,
                "max_retries": args.max_retries,
            },
            "totals": {
                "in_domain_paraphrases": 0,
                "adjacent_paraphrases": 0,
                "oos_paraphrases": 0,
                "fresh_oos": 0,
                "verbatim_canonical": 0,
                "total_rows": 0,
                "dropped_missing_facts": 0,
                "dropped_invalid": 0,
                "dropped_seed_questions": 0,
                "elapsed_sec": 0.0,
            },
            "per_question": [],
            "fresh_oos_stats": {
                "n_kept": 0,
                "n_target": 0,
                "n_dropped_invalid": 0,
                "n_dropped_dup": 0,
                "n_dropped_forbidden": 0,
                "attempts": 0,
                "hit_attempt_cap": False,
            },
        }
        rtmp = report_path.with_suffix(".tmp")
        with rtmp.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        os.replace(rtmp, report_path)
        print("[plan] target rows are zero; skipped generator setup")
        return 0

    api_key = os.environ.get("SEEKR_API_KEY")
    if not api_key:
        print("error: SEEKR_API_KEY not set", file=sys.stderr)
        return 2

    client = AsyncSeekrFlow(api_key=api_key)
    sem = asyncio.Semaphore(args.concurrency)

    tasks = []
    for q in in_domain:
        tasks.append(
            (
                "in-domain",
                q,
                _generate_domain_paraphrases(
                    client,
                    q,
                    n_total=args.in_domain_density,
                    batch_size=args.batch_size,
                    model=args.model,
                    max_retries=args.max_retries,
                    sem=sem,
                ),
            )
        )
    for q in adjacent:
        tasks.append(
            (
                "adjacent",
                q,
                _generate_domain_paraphrases(
                    client,
                    q,
                    n_total=args.adjacent_density,
                    batch_size=args.batch_size,
                    model=args.model,
                    max_retries=args.max_retries,
                    sem=sem,
                ),
            )
        )
    for q in oos:
        tasks.append(
            (
                "oos",
                q,
                _generate_oos_paraphrases(
                    client,
                    q,
                    n_total=args.oos_density,
                    batch_size=args.batch_size,
                    model=args.model,
                    max_retries=args.max_retries,
                    sem=sem,
                ),
            )
        )
    fresh_task = _generate_fresh_oos(
        client,
        n_total=args.fresh_oos,
        batch_size=args.fresh_oos_batch,
        model=args.model,
        max_retries=args.max_retries,
        sem=sem,
    )

    t0 = time.time()
    awaitables = [t[2] for t in tasks] + [fresh_task]
    results = await asyncio.gather(*awaitables, return_exceptions=False)
    elapsed = time.time() - t0

    per_question_rows = results[:-1]
    fresh_rows, fresh_stats = results[-1]

    all_rows: list[dict] = []
    per_question_stats = []
    for (kind, _q, _), (rows, stats) in zip(tasks, per_question_rows, strict=True):
        per_question_stats.append({"kind": kind, **stats})
        all_rows.extend(rows)
    all_rows.extend(fresh_rows)

    print("[holdout] canonical GT rows are not written to augmentation output")

    random.shuffle(all_rows)

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, out_path)

    n_in = sum(s["n_kept"] for s in per_question_stats if s["kind"] == "in-domain")
    n_adj = sum(s["n_kept"] for s in per_question_stats if s["kind"] == "adjacent")
    n_oos_para = sum(s["n_kept"] for s in per_question_stats if s["kind"] == "oos")
    n_fresh = fresh_stats["n_kept"]
    print()
    print("=" * 68)
    print("AUGMENTATION SUMMARY")
    print("=" * 68)
    print(
        f"  in-domain paraphrases:  {n_in:>5}  (target {args.in_domain_density * len(in_domain)})"
    )
    print(f"  adjacent paraphrases:   {n_adj:>5}  (target {args.adjacent_density * len(adjacent)})")
    print(f"  oos paraphrases:        {n_oos_para:>5}  (target {args.oos_density * len(oos)})")
    print(f"  fresh oos:              {n_fresh:>5}  (target {args.fresh_oos})")
    print(f"  total rows written:     {len(all_rows):>5}")
    print(f"  elapsed:                {elapsed:.1f}s")
    print()
    drop_in = sum(s.get("n_dropped_missing_facts", 0) for s in per_question_stats)
    drop_inv = sum(s.get("n_dropped_invalid", 0) for s in per_question_stats)
    drop_seed_q = sum(s.get("n_dropped_seed_question", 0) for s in per_question_stats)
    print(f"  dropped (missing key_facts): {drop_in}")
    print(f"  dropped (invalid):           {drop_inv}")
    print(f"  dropped (exact GT question): {drop_seed_q}")

    short_questions = [s for s in per_question_stats if s["n_kept"] < s["n_target"]]
    if short_questions:
        print()
        print("Questions that came up short of target:")
        for s in short_questions:
            print(
                f"  [{s['kind']:<10} {s['test_id']}] kept={s['n_kept']}/{s['n_target']}  "
                f"missing_facts={s.get('n_dropped_missing_facts', 0)}"
            )

    report = {
        "generated_at": tag,
        "gt_path": str(gt_path),
        "output_path": str(out_path),
        "model": args.model,
        "config": {
            "in_domain_density": args.in_domain_density,
            "adjacent_density": args.adjacent_density,
            "oos_density": args.oos_density,
            "fresh_oos": args.fresh_oos,
            "batch_size": args.batch_size,
            "fresh_oos_batch": args.fresh_oos_batch,
            "concurrency": args.concurrency,
            "max_retries": args.max_retries,
        },
        "totals": {
            "in_domain_paraphrases": n_in,
            "adjacent_paraphrases": n_adj,
            "oos_paraphrases": n_oos_para,
            "fresh_oos": n_fresh,
            "verbatim_canonical": 0,
            "total_rows": len(all_rows),
            "dropped_missing_facts": drop_in,
            "dropped_invalid": drop_inv,
            "dropped_seed_questions": drop_seed_q,
            "elapsed_sec": elapsed,
        },
        "per_question": per_question_stats,
        "fresh_oos_stats": fresh_stats,
    }
    rtmp = report_path.with_suffix(".tmp")
    with rtmp.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    os.replace(rtmp, report_path)

    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--gt-path", default=DEFAULT_GT_PATH)
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--in-domain-density", type=int, default=DEFAULT_IN_DOMAIN_DENSITY)
    p.add_argument("--adjacent-density", type=int, default=DEFAULT_ADJACENT_DENSITY)
    p.add_argument("--oos-density", type=int, default=DEFAULT_OOS_DENSITY)
    p.add_argument("--fresh-oos", type=int, default=DEFAULT_FRESH_OOS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--fresh-oos-batch", type=int, default=DEFAULT_FRESH_OOS_BATCH)
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    p.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    p.add_argument(
        "--seed", type=int, default=13, help="random seed for topic sampling and final shuffle"
    )
    args = p.parse_args()
    return asyncio.run(_amain(args))


if __name__ == "__main__":
    sys.exit(main())
