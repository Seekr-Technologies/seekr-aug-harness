"""Stage 1 of contestations augmentation.

Takes {question, ft_output, contestation, domain} contestation rows and produces a
GT-schema corrected_seed.jsonl for the Stage 2 paraphrase and merge pipeline.

Per contestation row:
  1. Open N=draft_candidates separate drafter threads with varied temps.
  2. Mechanical key_facts gate (mirrors build_gt_augmentation.py:117).
  3. Pick best passing candidate; if none, mechanical-revise.
  4. Judge call on a fresh judge thread (separate retrieval-equipped agent).
  5. If judge fails: revise on drafter thread; re-gate; re-judge. ≤max_revisions.
  6. Emit ContestationRowResult — status="ok", "degraded", "judge_unavailable", or "skipped".
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
import uuid
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from seekrai.types import ModelSettings

logger = logging.getLogger(__name__)

# ── Prompt templates ──────────────────────────────────────────────────────────

DRAFTER_PROMPT_TEMPLATE = """You are correcting a fine-tuned model's poor answer to a question.

QUESTION: {question}

PREVIOUS BAD ANSWER: {ft_output}

USER CONTESTATION (why the previous answer was wrong):
{contestation}

DOMAIN: {domain}

Use your file_search and web_search tools to ground your corrected answer in
source documents. Address every concern raised in the contestation.

Return JSON with:
- plan: brief reasoning (3-5 sentences) on how you'll address the contestation
- ground_truth: the corrected answer (≥50 chars, suitable as authoritative reference)
- key_facts: 3-7 short phrases that any correct paraphrase MUST contain.
  These are the load-bearing claims; pick distinctive, hard-to-paraphrase tokens
  (e.g., specific dollar amounts, agency names, "yes"/"no" stances).
- grading_notes: one line on what makes a correct answer (for downstream eval)
- contestation_address: one sentence on how this answer specifically addresses
  the contestation (forcing function — articulate the fix)

CRITICAL — key_facts must be subset of ground_truth.

Every string in key_facts MUST appear (case-insensitive substring match) inside
ground_truth. A downstream filter rejects rows that violate this; if you list
a fact that isn't in your answer, the row gets dropped.

Before finishing your JSON response, run this self-check:

  for each key_fact you wrote:
      if key_fact.lower() not in ground_truth.lower():
          either (a) remove key_fact from your list, or
                 (b) edit ground_truth to include key_fact verbatim.
      repeat until every key_fact passes the check.

Examples of what NOT to do:

  WRONG  ground_truth = "The income limit is $1,750/month."
         key_facts    = ["$1,750", "Food Stamp Manual"]
         (Food Stamp Manual is in the contestation but NOT in the answer —
          either cite the manual in the answer or remove it from key_facts.
          $1,750 is fine: "$1,750" IS a substring of "$1,750/month".)

  RIGHT  ground_truth = "Per the Food Stamp Manual Section 63-1101, the
                        gross income limit for a family of 5 is $1,750/month."
         key_facts    = ["$1,750", "Food Stamp Manual Section 63-1101",
                        "family of 5"]"""


DRAFTER_REVISE_FOR_FACTS_TEMPLATE = """Your previous draft is missing these key_facts (they're not in ground_truth verbatim): {missing_facts}

Revise your previous answer to include all of them verbatim. Output the same
JSON structure as before."""


DRAFTER_REVISE_FOR_JUDGE_TEMPLATE = """The judge identified these issues with your previous draft:
- Missing key_facts: {missing_facts}
- Unaddressed aspects of the contestation: {unaddressed_aspects}
- Unsupported claims: {unsupported_claims}
- Judge reasoning: {reason}

Revise your previous answer to fix all of these. Output the same JSON
structure as before. Make sure every key_fact you list appears verbatim
in ground_truth."""


JUDGE_PROMPT_TEMPLATE = """You are independently fact-checking a corrected answer for fidelity to source documents and coverage of a specific user contestation.

QUESTION: {question}

PREVIOUS BAD ANSWER (for context): {ft_output}

USER CONTESTATION: {contestation}

DRAFTED CORRECTED ANSWER: {ground_truth}

CLAIMED KEY FACTS: {key_facts}

Use your file_search and web_search tools to verify the drafted answer is
supported by source documents. Then return JSON with:
- verdict: "pass" or "fail"
- missing_facts: claimed key_facts that are NOT actually in the drafted answer
  verbatim (should be empty if mechanical gate already passed; flag if not)
- unaddressed_aspects: aspects of the contestation the drafted answer does
  not address
- unsupported_claims: assertions in the drafted answer that you cannot find
  support for in retrievable sources
- reason: 2-3 sentence explanation of the verdict

Pass criteria: contestation fully addressed AND no unsupported claims AND
all key_facts present."""


# ── Structured-output JSON schemas (passed via agents.runs.run(response_format=...)) ──
#
# NB: seekrai.types.agents.runs.ResponseFormat.from_value() wraps the dict you
# pass in `{"json_schema": <dict>}`, so the dict here must BE the JSON Schema
# (i.e., starting with `{"type": "object", "properties": {...}, "required":
# [...]}` — NOT wrapped in the OpenAI-style `{"type": "json_schema", "schema":
# {...}}` outer envelope). If you wrap, the backend reads `json_schema["type"]`
# as "json_schema" instead of "object" and structured output silently fails.

DRAFTER_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "object",
    "properties": {
        "plan": {"type": "string"},
        "ground_truth": {"type": "string", "minLength": 50},
        "key_facts": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
        },
        "grading_notes": {"type": "string"},
        "contestation_address": {"type": "string"},
    },
    "required": [
        "plan",
        "ground_truth",
        "key_facts",
        "grading_notes",
        "contestation_address",
    ],
}


JUDGE_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "fail"]},
        "missing_facts": {"type": "array", "items": {"type": "string"}},
        "unaddressed_aspects": {"type": "array", "items": {"type": "string"}},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
}


VALID_DOMAINS: frozenset[str] = frozenset(("in-domain", "adjacent-domain", "out-of-domain"))


# ── Dataclasses ───────────────────────────────────────────────────────────────


@dataclass
class ContestationRow:
    """One row from the user's --contestations file, validated."""

    test_id: str
    domain: str
    question: str
    ft_output: str
    contestation: str


@dataclass
class DraftAttempt:
    """One drafter response (parsed structured output) attached to its thread."""

    thread_id: str
    temperature: float
    plan: str
    ground_truth: str
    key_facts: list[str]
    grading_notes: str
    contestation_address: str


@dataclass
class JudgeVerdict:
    """Parsed structured output from a judge run."""

    verdict: str  # "pass" | "fail"
    missing_facts: list[str]
    unaddressed_aspects: list[str]
    unsupported_claims: list[str]
    reason: str


@dataclass
class ContestationRowResult:
    """One row's Stage-1 output; only status="ok" rows feed corrected_seed.jsonl."""

    test_id: str
    domain: str
    question: str
    ground_truth: str
    key_facts: list[str]
    grading_notes: str
    n_revisions: int
    judge_verdicts: list[str]
    status: str  # "ok" | "degraded" | "judge_unavailable" | "skipped"
    skip_reason: str | None = None


@dataclass
class ContestationsConfig:
    drafter_agent_id: str
    # Optional existing judge agent to reuse. When unset, the harness creates a
    # temporary judge agent and deletes it after the run.
    judge_agent_id: str | None = None
    # Keep a judge created by this run instead of deleting it. No effect when
    # judge_agent_id is provided, because reused judges are never deleted.
    keep_judge: bool = False
    # The judge must be agent-deployable on the target SeekrFlow cluster. This
    # default is a broadly useful deployable model; override it when needed.
    judge_model: str = "Qwen/Qwen2.5-72B-Instruct"
    judge_top_k: int | None = None
    draft_candidates: int = 3
    max_revisions: int = 5
    judge_retries: int = 5
    # Agent-level reasoning effort for the judge. The default favors richer
    # agent planning; use "medium" for a more conservative, lower-cost judge.
    # Valid values: "low" | "medium" | "high" | "performance_optimized" |
    # "speed_optimized" (seekrai.types.enums.ReasoningEffort).
    judge_reasoning_effort: str = "performance_optimized"
    judge_top_k_multiplier: int = 3
    judge_top_k_cap: int = 30
    draft_temperatures: list[float] = field(default_factory=lambda: [0.2, 0.5, 0.8])
    # Each concurrent row opens ~(draft_candidates + judge_retries) sockets.
    # macOS default fd limit is 256; keep this low or run `ulimit -n 1024` first.
    concurrency: int = 2
    async_mode: bool = False
    # Max wall-clock seconds to wait for the judge agent to reach ACTIVE
    # status. 600s (10 min) is enough for a warm model; cold-loading a
    # 70B+ judge from disk on 1 GPU can legitimately take 15-20 min, so
    # operators can bump this. Pre-warming via chat.completions before
    # the harness run is the recommended workaround when this trips.
    judge_deploy_timeout_sec: int = 600


def _draft_candidate_temperatures(config: ContestationsConfig) -> list[float]:
    if config.draft_candidates < 1:
        raise ValueError("draft_candidates must be >= 1")
    configured = list(config.draft_temperatures) or [0.2]
    if config.draft_candidates <= len(configured):
        return configured[: config.draft_candidates]
    return configured + [configured[-1]] * (config.draft_candidates - len(configured))


@dataclass
class ContestationsReport:
    judge_agent_id: str
    n_rows: int
    n_ok: int
    n_degraded: int
    n_judge_unavailable: int
    n_skipped: int
    rows: list[ContestationRowResult] = field(default_factory=list)


# ── Validation helpers ────────────────────────────────────────────────────────


def _synth_test_id(idx: int) -> str:
    """Synthesize a deterministic test_id when the user's row didn't carry one."""
    return f"contestations_{idx}"


def _validate_contestation_row(row: dict[str, Any], idx: int) -> ContestationRow:
    """Validate one row from the contestations file and return a ContestationRow.

    Raises ValueError with the row index and missing/invalid field name on
    schema violations. test_id is synthesized via _synth_test_id if absent.
    """
    required = ("question", "ft_output", "contestation", "domain")
    for field_name in required:
        value = row.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"row {idx}: missing or empty required field '{field_name}'")

    domain = row["domain"]
    if domain not in VALID_DOMAINS:
        raise ValueError(
            f"row {idx}: invalid domain '{domain}'. Must be one of {sorted(VALID_DOMAINS)}."
        )

    test_id = row.get("test_id")
    if not isinstance(test_id, str) or not test_id.strip():
        test_id = _synth_test_id(idx)

    return ContestationRow(
        test_id=test_id,
        domain=domain,
        question=row["question"],
        ft_output=row["ft_output"],
        contestation=row["contestation"],
    )


def _load_contestation_rows(contestations_path: Path) -> list[ContestationRow]:
    """Load contestation records from JSON / JSONL / `{"questions":[...]}` shape.

    Mirrors the augmentation orchestrator's contestations-file auto-detect:
      - JSON object with top-level "questions" array → use that array
      - JSON array of records → use as-is
      - JSONL (one record per line, blank lines ignored) → parse each
    Each record is run through _validate_contestation_row. Empty input → empty list.
    """
    text = contestations_path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    rows: list[dict[str, Any]] = []
    if text[0] in ("{", "["):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and isinstance(obj.get("questions"), list):
                rows = obj["questions"]
            elif isinstance(obj, list):
                rows = obj
            else:
                rows = []
        except json.JSONDecodeError:
            rows = []

    if not rows:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    return [_validate_contestation_row(row, idx) for idx, row in enumerate(rows)]


# ── Punctuation stripping constant (mirrors build_gt_augmentation.py) ─────────

_PUNCT_STRIP = ",.;:!?()[]{}\"'"


def _tokenize_for_match(text: str) -> list[str]:
    """Lowercase, normalize internal `/` and `-` to spaces, split on whitespace,
    strip edge punctuation, drop tokens < 2 chars.

    Mirrors build_gt_augmentation.py:_tokenize_for_match exactly. See that
    function's docstring for why internal `/` and `-` are normalized.
    """
    out: list[str] = []
    normalized = text.lower().replace("/", " ").replace("-", " ")
    for raw in normalized.split():
        t = raw.strip(_PUNCT_STRIP)
        if len(t) >= 2:
            out.append(t)
    return out


def _mechanical_key_facts_check(answer: str, key_facts: list[str]) -> tuple[bool, list[str]]:
    """Check whether every key_fact is covered by the answer.

    MUST match build_gt_augmentation.py:117 _key_facts_covered's behavior so
    Stage 2 paraphrase expansion's filter is consistent with our gate. If our
    gate accepts but downstream rejects, paraphrases get silently dropped.

    Coverage rule (substring OR token-coverage):
      (a) Substring: case-insensitive substring of the answer. Catches
          tokenization edge cases like "$1,750" ⊂ "$1,750/month" where
          whitespace-tokenization makes them different tokens.
      (b) Token-coverage:
          - Both fact and answer tokenized via _tokenize_for_match (which
            normalizes internal `/` and `-` to spaces — see its docstring).
          - Short facts (≤3 tokens): ALL tokens must appear in answer token set.
          - Longer facts (>3 tokens): ≥70% of tokens must appear.
      A fact is covered if EITHER (a) or (b) passes. Blank / all-short-token
      facts are skipped (treated as passing).

    Returns (passed, missing_facts).
      - passed=True iff every non-empty fact is covered by (a) or (b).
      - passed=False if key_facts is empty (defensive — schema requires ≥1).
      - missing_facts is the list of facts that failed BOTH rules, preserving
        input order.
    """
    if not key_facts:
        return False, []

    answer_low = answer.lower()
    answer_tokens = set(_tokenize_for_match(answer))
    missing: list[str] = []
    for fact in key_facts:
        if not fact.strip():
            continue
        # Rule (a): substring fallback (handles "$1,750" ⊂ "$1,750/month")
        if fact.lower() in answer_low:
            continue
        # Rule (b): token-coverage (handles paraphrased phrasings)
        fact_tokens = list({t for t in _tokenize_for_match(fact)})
        if not fact_tokens:
            continue
        n = len(fact_tokens)
        required = n if n <= 3 else math.ceil(0.7 * n)
        matched = sum(1 for t in fact_tokens if t in answer_tokens)
        if matched < required:
            missing.append(fact)
    return (len(missing) == 0), missing


def _pick_best_passing(candidates: list[DraftAttempt]) -> DraftAttempt | None:
    """Return the best candidate that passes the mechanical gate, else None.

    "Best" = longest ground_truth (proxy for completeness). Ties broken by
    lowest temperature (more deterministic / faithful to the source).
    Returns None if no candidate passes.
    """
    passing = [c for c in candidates if _mechanical_key_facts_check(c.ground_truth, c.key_facts)[0]]
    if not passing:
        return None
    return max(passing, key=lambda c: (len(c.ground_truth), -c.temperature))


# ── Agent provisioning ────────────────────────────────────────────────────────


@dataclass
class InheritedToolConfig:
    """Tool config introspected from the drafter agent, used to materialize the judge.

    judge_top_k is computed by the orchestrator from drafter_top_k via the
    config's multiplier and cap; this dataclass just captures what the drafter has.
    """

    file_search_index: str
    drafter_top_k: int
    score_threshold: float
    has_web_search: bool
    web_search_description: str | None


def _introspect_drafter_tools(client: Any, drafter_agent_id: str) -> InheritedToolConfig:
    """Read the drafter agent's tool list and extract the FileSearch + WebSearch config.

    Hard-errors if the drafter has no FileSearch — we can't materialize a
    retrieval-equipped judge without inheriting its vector DB.

    Args:
        client: A SeekrFlow client (sync). Must expose agents.retrieve(agent_id).
        drafter_agent_id: The drafter's agent id, typically args.agent_id.

    Returns:
        InheritedToolConfig with the FileSearch index/top_k/score_threshold and
        the optional WebSearch tool description.
    """
    agent = client.agents.retrieve(drafter_agent_id)

    fs_index: str | None = None
    fs_top_k: int = 5
    fs_threshold: float = 0.0
    has_ws: bool = False
    ws_desc: str | None = None

    for tool in agent.tools or []:
        if getattr(tool, "name", None) == "file_search":
            env = getattr(tool, "tool_env", None)
            if env is not None:
                fs_index = getattr(env, "file_search_index", None)
                fs_top_k = getattr(env, "top_k", 5)
                fs_threshold = getattr(env, "score_threshold", 0.0)
        elif getattr(tool, "name", None) == "web_search":
            has_ws = True
            env = getattr(tool, "tool_env", None)
            if env is not None:
                ws_desc = getattr(env, "web_search_tool_description", None)

    if fs_index is None:
        raise RuntimeError(
            f"Drafter agent {drafter_agent_id!r} has no FileSearch tool. "
            "We cannot materialize a retrieval-equipped judge without inheriting "
            "the drafter's vector DB. Either add FileSearch to the drafter or "
            "use a different --agent-id."
        )

    return InheritedToolConfig(
        file_search_index=fs_index,
        drafter_top_k=fs_top_k,
        score_threshold=fs_threshold,
        has_web_search=has_ws,
        web_search_description=ws_desc,
    )


def validate_drafter_agent(client: Any, drafter_agent_id: str) -> InheritedToolConfig:
    """Validate that a drafter agent can support contestations augmentation.

    Returns the inherited FileSearch/WebSearch config or raises RuntimeError
    with a user-actionable message.
    """
    return _introspect_drafter_tools(client, drafter_agent_id)


def _judge_agent_name() -> str:
    """Recognizable name pattern: sf-aug-judge-<YYYYMMDD-HHMMSS>-<8charuuid>.

    Lets `client.agents.list_agents()` find leaked agents from crashed runs.
    """
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    short_uuid = uuid.uuid4().hex[:8]
    return f"sf-aug-judge-{ts}-{short_uuid}"


def _find_agent_by_name(client: Any, name: str, *, timeout_sec: float = 30.0) -> Any | None:
    """Return an agent with `name`, allowing for post-create list consistency lag."""
    deadline = time.monotonic() + timeout_sec
    while True:
        try:
            agents = client.agents.list_agents()
        except Exception:
            agents = []
        for agent in agents or []:
            if getattr(agent, "name", None) == name:
                return agent
        if time.monotonic() >= deadline:
            return None
        time.sleep(2)


def _create_judge_agent(
    client: Any,
    *,
    inherited: InheritedToolConfig,
    judge_model: str,
    judge_top_k: int,
    reasoning_effort: str = "performance_optimized",
) -> Any:
    """Create a judge agent with FileSearch (inherited index, judge_top_k override),
    optionally WebSearch, on the requested model.

    `reasoning_effort` is passed through to CreateAgentRequest as a
    seekrai ReasoningEffort enum (auto-converted from string). Default
    "performance_optimized" requests richer judge planning. See the field
    comment on ContestationsConfig.judge_reasoning_effort.

    Returns the just-created Agent object (status is typically DEPLOYING).
    Caller is responsible for `_wait_for_active` and final `_delete_judge_agent`.
    """
    from seekrai.types.agents.agent import CreateAgentRequest
    from seekrai.types.agents.tools import (
        FileSearch,
        FileSearchEnv,
        WebSearch,
        WebSearchEnv,
    )
    from seekrai.types.enums import ReasoningEffort

    tools: list[Any] = [
        FileSearch(
            tool_env=FileSearchEnv(
                file_search_index=inherited.file_search_index,
                document_tool_desc=("Verify the drafted answer is supported by source documents."),
                top_k=judge_top_k,
                score_threshold=inherited.score_threshold,
            )
        )
    ]
    if inherited.has_web_search:
        tools.append(
            WebSearch(
                tool_env=WebSearchEnv(
                    web_search_tool_description=(
                        inherited.web_search_description or "Search the web to verify claims."
                    )
                )
            )
        )

    judge_name = _judge_agent_name()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="This field is deprecated. Use tool_ids instead.",
            category=DeprecationWarning,
        )
        request = CreateAgentRequest(
            name=judge_name,
            instructions=(
                "You are an independent fact-checker. Verify drafted answers "
                "against source documents and judge whether they address the "
                "user's contestation."
            ),
            tools=tools,
            model_id=judge_model,
            reasoning_effort=ReasoningEffort(reasoning_effort),
        )
    try:
        return client.agents.create(request)
    except Exception as exc:
        recovered = _find_agent_by_name(client, judge_name)
        if recovered is not None:
            print(
                "  [judge agent] create returned an error after the agent was "
                f"created; recovered {recovered.id} by name and will wait for it "
                f"to become ACTIVE. Original error: {type(exc).__name__}: {exc}",
                flush=True,
            )
            return recovered
        raise


def _agent_status_name(agent: Any) -> str:
    """Return the upper-cased status name for an agent, robust across enum / string.

    seekrai's `Agent.status` is an `AgentStatus(str, Enum)` whose str repr is
    `"AgentStatus.ACTIVE"`, not its value (which is `"Active"`). `enum.name`
    correctly returns `"ACTIVE"`. Falls back to `str()` for tests and simple
    stand-ins that return a plain string.
    """
    status = getattr(agent, "status", "")
    return getattr(status, "name", str(status)).upper()


def _wait_for_active(
    client: Any, agent_id: str, *, max_wait: int = 600, poll_interval: int = 5
) -> None:
    """Poll agents.retrieve until status == 'ACTIVE'. Raise on FAILED or timeout.

    Logs each new status as it changes so operators see progress.
    """
    deadline = time.monotonic() + max_wait
    last_logged: str | None = None
    while time.monotonic() < deadline:
        agent = client.agents.retrieve(agent_id)
        status = _agent_status_name(agent)
        if status != last_logged:
            print(f"  [judge agent {agent_id}] status: {status}", flush=True)
            last_logged = status
        if status == "ACTIVE":
            return
        if status == "FAILED":
            raise RuntimeError(
                f"Judge agent {agent_id!r} reached FAILED status before becoming ACTIVE."
            )
        time.sleep(poll_interval)
    raise RuntimeError(
        f"Judge agent {agent_id!r} timed out waiting for ACTIVE status (after {max_wait}s)."
    )


def _delete_judge_agent(client: Any, agent_id: str) -> None:
    """Best-effort deletion of the judge agent. Swallows errors (the caller's
    finally block must always run; we log but don't re-raise).
    """
    try:
        client.agents.delete(agent_id)
    except Exception:
        # Caller (run_contestations) is responsible for surfacing any cleanup
        # failure to the operator (sidecar file is left in place).
        pass


# ── Per-row agent calls ───────────────────────────────────────────────────────


def _extract_assistant_text(content: Any) -> str:
    """Extract the assistant's text from a ThreadMessage.content (which may be
    a plain string OR a list of OutputMessage objects with output_text type).
    Mirrors the helper in seekrai/tests/integration/.../test_agents_web_search.py.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            getattr(item, "text", "")
            for item in content
            if getattr(item, "type", None) == "output_text"
        )
    return ""


async def _await_run_completion(
    client: Any, *, agent_id: str, run_id: str, thread_id: str, poll_interval: float = 1.0
) -> None:
    """Poll runs.retrieve until status is 'completed'. Raise on 'failed' / 'canceled'.

    Uses the same enum-safe status extraction as _agent_status_name — seekrai's
    `RunStatus` is an enum whose str repr is `"RunStatus.COMPLETED"`, not
    `"completed"`. Compare via `.name` instead.
    """
    while True:
        run = await client.agents.runs.retrieve(run_id=run_id, thread_id=thread_id)
        run_status_obj = getattr(run, "status", "")
        status = getattr(run_status_obj, "name", str(run_status_obj)).upper()
        if status == "COMPLETED":
            return
        if status in ("FAILED", "CANCELED", "CANCELLED"):
            error_detail = getattr(run, "last_error", None) or getattr(run, "error", None)
            raise RuntimeError(
                f"Run {run_id!r} ended with status {status!r}, expected 'COMPLETED'."
                + (f" error={error_detail!r}" if error_detail else "")
            )
        await asyncio.sleep(poll_interval)


async def _run_drafter_turn(
    client: Any,
    *,
    drafter_agent_id: str,
    thread_id: str,
    user_message: str,
    temperature: float,
    response_format: dict[str, Any],
    max_retries: int = 3,
) -> DraftAttempt:
    """Send one user message on an existing drafter thread, await completion,
    parse the assistant's structured-output JSON, and return a DraftAttempt.

    Retries up to max_retries times if the assistant returns malformed JSON.
    """
    last_err: Exception | None = None
    for _attempt in range(max_retries):
        await client.agents.threads.create_message(
            thread_id=thread_id, role="user", content=user_message
        )
        run = await client.agents.runs.run(
            agent_id=drafter_agent_id,
            thread_id=thread_id,
            stream=False,
            model_settings=ModelSettings(temperature=temperature),
            response_format=response_format,
        )
        await _await_run_completion(
            client,
            agent_id=drafter_agent_id,
            run_id=run.run_id,
            thread_id=thread_id,
        )

        messages = await client.agents.threads.list_messages(
            thread_id=thread_id, limit=20, order="desc"
        )
        assistant_msgs = [m for m in messages if getattr(m, "role", None) == "assistant"]
        if not assistant_msgs:
            last_err = ValueError("no assistant message returned")
            continue

        text = _extract_assistant_text(assistant_msgs[0].content)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            last_err = ValueError(f"malformed structured output: {exc}")
            continue

        try:
            return DraftAttempt(
                thread_id=thread_id,
                temperature=temperature,
                plan=payload["plan"],
                ground_truth=payload["ground_truth"],
                key_facts=list(payload["key_facts"]),
                grading_notes=payload["grading_notes"],
                contestation_address=payload["contestation_address"],
            )
        except (KeyError, TypeError) as exc:
            last_err = ValueError(f"malformed structured output: missing field {exc}")
            continue

    assert last_err is not None
    raise last_err


async def _draft_candidates(
    client: Any,
    *,
    drafter_agent_id: str,
    row: ContestationRow,
    temperatures: list[float],
    max_retries: int = 3,
) -> list[DraftAttempt]:
    """Issue N=len(temperatures) initial drafts concurrently, each on its own thread.

    SeekrFlow thread runs are sequential turns within a conversation; concurrent
    independent drafts therefore require independent threads. Each candidate's
    thread becomes a candidate-specific thread that the orchestrator may later
    use as the active drafter thread for revisions.

    Returns a list of DraftAttempt — one per candidate that completed without
    irrecoverable error. Order is not guaranteed; callers select via
    _pick_best_passing.
    """
    prompt = DRAFTER_PROMPT_TEMPLATE.format(
        question=row.question,
        ft_output=row.ft_output,
        contestation=row.contestation,
        domain=row.domain,
    )

    async def _one_candidate(temperature: float) -> DraftAttempt:
        last_err: BaseException | None = None
        for attempt in range(max_retries):
            try:
                thread = await client.agents.threads.create()
                return await _run_drafter_turn(
                    client,
                    drafter_agent_id=drafter_agent_id,
                    thread_id=thread.id,
                    user_message=prompt,
                    temperature=temperature,
                    response_format=DRAFTER_RESPONSE_FORMAT,
                    max_retries=1,
                )
            except Exception as exc:
                last_err = exc
                if attempt < max_retries - 1:
                    logger.warning(
                        "drafter candidate retry %d/%d for test_id=%r after %s: %s",
                        attempt + 1,
                        max_retries,
                        row.test_id,
                        type(exc).__name__,
                        exc,
                    )
        assert last_err is not None
        raise last_err

    results = await asyncio.gather(
        *(_one_candidate(t) for t in temperatures), return_exceptions=True
    )
    candidates: list[DraftAttempt] = []
    for i, r in enumerate(results):
        if isinstance(r, DraftAttempt):
            candidates.append(r)
        else:
            logger.warning(
                "drafter candidate %d/%d failed for test_id=%r: %s: %s",
                i + 1,
                len(temperatures),
                row.test_id,
                type(r).__name__,
                r,
            )
    if not candidates:
        errors = [r for r in results if isinstance(r, BaseException)]
        if errors:
            samples = "; ".join(f"{type(exc).__name__}: {exc}" for exc in errors[:3])
            if len(errors) > 3:
                samples += f"; ... {len(errors) - 3} more"
            raise RuntimeError(f"all {len(errors)} candidate(s) raised: {samples}")
    return candidates


async def _revise_for_missing_facts(
    client: Any,
    *,
    drafter_agent_id: str,
    thread_id: str,
    temperature: float,
    missing_facts: list[str],
    max_retries: int = 3,
) -> DraftAttempt:
    """Send a revise turn on an existing drafter thread asking the model to
    include the listed missing key_facts verbatim. Returns the new DraftAttempt.
    """
    user_message = DRAFTER_REVISE_FOR_FACTS_TEMPLATE.format(
        missing_facts=", ".join(missing_facts) or "(none)"
    )
    return await _run_drafter_turn(
        client,
        drafter_agent_id=drafter_agent_id,
        thread_id=thread_id,
        user_message=user_message,
        temperature=temperature,
        response_format=DRAFTER_RESPONSE_FORMAT,
        max_retries=max_retries,
    )


async def _revise_for_judge(
    client: Any,
    *,
    drafter_agent_id: str,
    thread_id: str,
    temperature: float,
    verdict: JudgeVerdict,
    max_retries: int = 3,
) -> DraftAttempt:
    """Send a revise turn on an existing drafter thread that includes the judge's
    full verdict detail (missing_facts, unaddressed_aspects, unsupported_claims, reason).
    Returns the new DraftAttempt.
    """
    user_message = DRAFTER_REVISE_FOR_JUDGE_TEMPLATE.format(
        missing_facts=", ".join(verdict.missing_facts) or "(none)",
        unaddressed_aspects=", ".join(verdict.unaddressed_aspects) or "(none)",
        unsupported_claims=", ".join(verdict.unsupported_claims) or "(none)",
        reason=verdict.reason,
    )
    return await _run_drafter_turn(
        client,
        drafter_agent_id=drafter_agent_id,
        thread_id=thread_id,
        user_message=user_message,
        temperature=temperature,
        response_format=DRAFTER_RESPONSE_FORMAT,
        max_retries=max_retries,
    )


async def _judge_draft(
    client: Any,
    *,
    judge_agent_id: str,
    row: ContestationRow,
    draft: DraftAttempt,
    max_retries: int = 5,
) -> JudgeVerdict:
    """Run the judge on a fresh judge thread. Returns the parsed JudgeVerdict.

    Each judge call gets its own thread so the judge's context is fresh per
    row-revision iteration (the judge doesn't see earlier judging in this
    contestation row — that prevents "anchoring" on prior verdicts).

    Retries (max_retries) cover BOTH transport-level failures (run creation,
    completion-await timeouts/RUN_FAILED, network/API exceptions, missing
    assistant message) AND parse-level failures (malformed JSON, missing
    keys, invalid verdict). Each retry uses a fresh thread so a stale
    failed run can't poison the next attempt.
    """
    user_message = JUDGE_PROMPT_TEMPLATE.format(
        question=row.question,
        ft_output=row.ft_output,
        contestation=row.contestation,
        ground_truth=draft.ground_truth,
        key_facts=", ".join(draft.key_facts),
    )

    last_err: Exception | None = None
    for _attempt in range(max_retries):
        try:
            thread = await client.agents.threads.create()
            await client.agents.threads.create_message(
                thread_id=thread.id, role="user", content=user_message
            )
            run = await client.agents.runs.run(
                agent_id=judge_agent_id,
                thread_id=thread.id,
                stream=False,
                response_format=JUDGE_RESPONSE_FORMAT,
            )
            await _await_run_completion(
                client,
                agent_id=judge_agent_id,
                run_id=run.run_id,
                thread_id=thread.id,
            )
            messages = await client.agents.threads.list_messages(
                thread_id=thread.id, limit=20, order="desc"
            )
            assistant = next((m for m in messages if getattr(m, "role", None) == "assistant"), None)
            if assistant is None:
                last_err = ValueError("judge returned no assistant message")
                continue
            text = _extract_assistant_text(assistant.content)
            payload = json.loads(text)
            verdict = payload["verdict"]
            if verdict not in ("pass", "fail"):
                raise ValueError(f"invalid verdict: {verdict!r}")
            return JudgeVerdict(
                verdict=verdict,
                missing_facts=list(payload.get("missing_facts", [])),
                unaddressed_aspects=list(payload.get("unaddressed_aspects", [])),
                unsupported_claims=list(payload.get("unsupported_claims", [])),
                reason=payload.get("reason", ""),
            )
        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
            last_err = ValueError(f"judge returned malformed verdict: {exc}")
            logger.warning(
                "judge parse error on attempt %d/%d for test_id=%r: %s",
                _attempt + 1,
                max_retries,
                row.test_id,
                last_err,
            )
            continue
        except Exception as exc:
            last_err = exc
            logger.warning(
                "judge transport error on attempt %d/%d for test_id=%r: %s: %s",
                _attempt + 1,
                max_retries,
                row.test_id,
                type(exc).__name__,
                exc,
            )
            continue

    assert last_err is not None
    raise last_err


async def _run_contestation_row(
    async_client: Any,
    *,
    config: ContestationsConfig,
    judge_agent_id: str,
    row: ContestationRow,
) -> ContestationRowResult:
    """Process one contestation row end-to-end through the per-contestation state machine.

    Steps:
      [1] Best-of-N draft (concurrent on N separate drafter threads).
      [2] Mechanical gate per candidate.
      [3] Candidate selection (or mechanical-revise the lowest-miss).
      [4] Judge call (fresh thread).
      [5] Verdict handling: pass → emit; fail → revise on active drafter
          thread, re-gate, re-judge. Repeat ≤ max_revisions.
      [6] Termination: ok / degraded / judge_unavailable / skipped.
    """
    # Step 1: best-of-N initial drafts
    try:
        candidates = await _draft_candidates(
            async_client,
            drafter_agent_id=config.drafter_agent_id,
            row=row,
            temperatures=_draft_candidate_temperatures(config),
        )
    except Exception as exc:
        return ContestationRowResult(
            test_id=row.test_id,
            domain=row.domain,
            question=row.question,
            ground_truth="",
            key_facts=[],
            grading_notes="",
            n_revisions=0,
            judge_verdicts=[],
            status="skipped",
            skip_reason=f"drafter_failure: {type(exc).__name__}: {exc}",
        )

    if not candidates:
        return ContestationRowResult(
            test_id=row.test_id,
            domain=row.domain,
            question=row.question,
            ground_truth="",
            key_facts=[],
            grading_notes="",
            n_revisions=0,
            judge_verdicts=[],
            status="skipped",
            skip_reason="drafter_failure: all N candidates raised",
        )

    # Step 2-3: pick best passing or mechanical-revise the lowest-miss
    n_revisions = 0
    selected = _pick_best_passing(candidates)
    if selected is None:
        # Lowest-miss candidate
        scored = [
            (len(_mechanical_key_facts_check(c.ground_truth, c.key_facts)[1]), c)
            for c in candidates
        ]
        scored.sort(key=lambda x: x[0])
        lowest = scored[0][1]
        _, missing = _mechanical_key_facts_check(lowest.ground_truth, lowest.key_facts)
        try:
            selected = await _revise_for_missing_facts(
                async_client,
                drafter_agent_id=config.drafter_agent_id,
                thread_id=lowest.thread_id,
                temperature=lowest.temperature,
                missing_facts=missing,
            )
            n_revisions += 1
        except Exception:
            selected = lowest  # take it anyway and let the judge speak

    # Step 4: judge
    judge_verdicts: list[str] = []
    last_verdict: JudgeVerdict | None = None
    judge_failed = False
    try:
        last_verdict = await _judge_draft(
            async_client,
            judge_agent_id=judge_agent_id,
            row=row,
            draft=selected,
            max_retries=config.judge_retries,
        )
        judge_verdicts.append(last_verdict.verdict)
    except Exception:
        judge_failed = True

    if judge_failed:
        # Mechanical-gated draft is still better than the original ft_output
        passed_gate, _ = _mechanical_key_facts_check(selected.ground_truth, selected.key_facts)
        return ContestationRowResult(
            test_id=row.test_id,
            domain=row.domain,
            question=row.question,
            ground_truth=selected.ground_truth,
            key_facts=selected.key_facts,
            grading_notes=selected.grading_notes,
            n_revisions=n_revisions,
            judge_verdicts=["error"],
            status="judge_unavailable",
            skip_reason=None if passed_gate else "judge_unavailable_and_gate_failed",
        )

    # Step 5: revise loop
    while last_verdict.verdict == "fail" and n_revisions < config.max_revisions:
        try:
            selected = await _revise_for_judge(
                async_client,
                drafter_agent_id=config.drafter_agent_id,
                thread_id=selected.thread_id,
                temperature=selected.temperature,
                verdict=last_verdict,
            )
            n_revisions += 1
        except Exception:
            break  # degraded path below

        try:
            last_verdict = await _judge_draft(
                async_client,
                judge_agent_id=judge_agent_id,
                row=row,
                draft=selected,
                max_retries=config.judge_retries,
            )
            judge_verdicts.append(last_verdict.verdict)
        except Exception:
            judge_verdicts.append("error")
            break

    # Step 6: terminate
    # Final mechanical-gate re-check: even if the judge passed, if the agent's
    # claimed key_facts aren't actually in its ground_truth (drafter
    # hallucination), the row would be silently dropped by Stage 2's
    # build_gt_augmentation.py:117 _key_facts_covered filter. Catch this
    # here and flag as degraded with a specific skip_reason naming the
    # unsupported facts.
    final_gate_passed, final_missing = _mechanical_key_facts_check(
        selected.ground_truth, selected.key_facts
    )
    skip_reason: str | None = None
    if not final_gate_passed:
        # Final selected draft has key_facts not present (token-coverage)
        # in its ground_truth — Stage 2 would drop it. Flag as degraded
        # regardless of judge verdict so the operator sees it in the report.
        status = "degraded"
        skip_reason = (
            f"final_gate_failed: key_facts missing token coverage in ground_truth: "
            f"{final_missing!r}"
        )
    elif last_verdict and last_verdict.verdict == "pass":
        status = "ok"
    else:
        status = "degraded"

    return ContestationRowResult(
        test_id=row.test_id,
        domain=row.domain,
        question=row.question,
        ground_truth=selected.ground_truth,
        key_facts=selected.key_facts,
        grading_notes=selected.grading_notes,
        n_revisions=n_revisions,
        judge_verdicts=judge_verdicts,
        status=status,
        skip_reason=skip_reason,
    )


# ── Result serialization ──────────────────────────────────────────────────────


def _atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _serialize_result_to_seed_row(result: ContestationRowResult) -> str:
    """Render a ContestationRowResult (one contestation row's output) as the JSONL line that will feed Stage 2.

    Only the GT-schema fields are written (test_id, domain, question,
    ground_truth, key_facts, grading_notes). Telemetry fields (status,
    n_revisions, judge_verdicts, skip_reason) go into the report sidecar,
    not the seed.
    """
    return json.dumps(
        {
            "test_id": result.test_id,
            "domain": result.domain,
            "question": result.question,
            "ground_truth": result.ground_truth,
            "key_facts": result.key_facts,
            "grading_notes": result.grading_notes,
        },
        ensure_ascii=False,
    )


def _serialize_results_to_seed_text(results: list[ContestationRowResult]) -> str:
    accepted = [
        _serialize_result_to_seed_row(result) for result in results if result.status == "ok"
    ]
    return "".join(f"{line}\n" for line in accepted)


def _build_report(judge_agent_id: str, results: list[ContestationRowResult]) -> ContestationsReport:
    counts = {"ok": 0, "degraded": 0, "judge_unavailable": 0, "skipped": 0}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    return ContestationsReport(
        judge_agent_id=judge_agent_id,
        n_rows=len(results),
        n_ok=counts["ok"],
        n_degraded=counts["degraded"],
        n_judge_unavailable=counts["judge_unavailable"],
        n_skipped=counts["skipped"],
        rows=results,
    )


def _report_to_dict(
    report: ContestationsReport,
    *,
    include_judge_agent_id: bool = False,
) -> dict[str, Any]:
    """JSON-serializable form (ContestationRowResult → dict per contestation row)."""
    from dataclasses import asdict

    payload = {
        "n_rows": report.n_rows,
        "n_ok": report.n_ok,
        "n_degraded": report.n_degraded,
        "n_judge_unavailable": report.n_judge_unavailable,
        "n_skipped": report.n_skipped,
        "rows": [asdict(t) for t in report.rows],
    }
    if include_judge_agent_id:
        payload["judge_agent_id"] = report.judge_agent_id
    return payload


# ── Top-level orchestrator ────────────────────────────────────────────────────


async def _arun_contestations(
    contestations_path: Path,
    output_path: Path,
    config: ContestationsConfig,
    sync_client: Any,
    async_client: Any,
) -> ContestationsReport:
    """Async core. Loads contestation rows, materializes or reuses the judge agent,
    processes rows concurrently up to config.concurrency, streams results to disk,
    and tears down temporary judges in the finally block.

    sync_client is a SeekrFlow (sync) used for lifecycle calls:
    drafter introspection, judge agent create / wait / delete.
    async_client is an AsyncSeekrFlow used for all per-row await machinery:
    threads, runs, messages.
    """
    rows = _load_contestation_rows(contestations_path)

    seed_path = output_path.with_suffix(".corrected_seed.jsonl")
    report_path = output_path.with_suffix(".contestations_report.json")
    sidecar_path = output_path.with_suffix(".judge_agent_id.txt")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        _atomic_write_text(seed_path, "")
        report = _build_report("", [])
        _atomic_write_text(
            report_path,
            json.dumps(_report_to_dict(report), indent=2),
        )
        sidecar_path.unlink(missing_ok=True)
        return report

    # Drafter introspection (the function will hard-error if no FileSearch)
    inherited = _introspect_drafter_tools(sync_client, config.drafter_agent_id)
    judge_top_k = config.judge_top_k or min(
        inherited.drafter_top_k * config.judge_top_k_multiplier,
        config.judge_top_k_cap,
    )

    judge_agent_id = config.judge_agent_id
    created_judge_agent_id: str | None = None
    results: list[ContestationRowResult] = []

    try:
        if judge_agent_id is None:
            judge_agent = _create_judge_agent(
                sync_client,
                inherited=inherited,
                judge_model=config.judge_model,
                judge_top_k=judge_top_k,
                reasoning_effort=config.judge_reasoning_effort,
            )
            judge_agent_id = judge_agent.id
            created_judge_agent_id = judge_agent.id
            sidecar_path.write_text(judge_agent.id)
        else:
            sidecar_path.unlink(missing_ok=True)
        _wait_for_active(
            sync_client,
            judge_agent_id,
            max_wait=config.judge_deploy_timeout_sec,
        )

        sem = asyncio.Semaphore(config.concurrency)

        async def _process_one(
            idx: int, contestation_row: ContestationRow
        ) -> tuple[int, ContestationRowResult]:
            async with sem:
                return idx, await _run_contestation_row(
                    async_client,
                    config=config,
                    judge_agent_id=judge_agent_id,
                    row=contestation_row,
                )

        indexed_results: list[tuple[int, ContestationRowResult]] = []
        tasks = [asyncio.create_task(_process_one(i, r)) for i, r in enumerate(rows)]
        for completed, task in enumerate(asyncio.as_completed(tasks), start=1):
            idx, result = await task
            indexed_results.append((idx, result))
            print(
                "[contestations] corrected rows: "
                f"{completed}/{len(rows)} "
                f"(last={result.test_id}, status={result.status})",
                flush=True,
            )
        results = [result for _, result in sorted(indexed_results, key=lambda item: item[0])]
    finally:
        if created_judge_agent_id is not None and not config.keep_judge:
            try:
                _delete_judge_agent(sync_client, created_judge_agent_id)
                sidecar_path.unlink(missing_ok=True)
            except Exception:
                # leave sidecar in place so the user can see the leaked agent id
                pass

    report = _build_report(judge_agent_id or "", results)
    _atomic_write_text(seed_path, _serialize_results_to_seed_text(results))
    _atomic_write_text(
        report_path,
        json.dumps(
            _report_to_dict(
                report,
                include_judge_agent_id=bool(config.keep_judge or config.judge_agent_id),
            ),
            indent=2,
        ),
    )
    return report


def run_contestations(
    contestations_path: Path,
    output_path: Path,
    config: ContestationsConfig,
    sync_client: Any,
    async_client: Any,
) -> ContestationsReport:
    """Sync entry point — runs the async orchestrator via asyncio.run.

    sync_client is a SeekrFlow (sync) used for lifecycle calls:
    drafter introspection, judge agent create / wait / delete.
    async_client is an AsyncSeekrFlow used for all per-row await machinery:
    threads, runs, messages.

    Materializes a retrieval-equipped judge agent unless config.judge_agent_id is
    set, runs all contestation rows through the per-contestation state machine,
    and writes:
      - <output>.corrected_seed.jsonl    — Stage 1 GT-schema artifact
      - <output>.contestations_report.json — telemetry sidecar
      - <output>.judge_agent_id.txt      — recovery aid (deleted on success)

    Caller is responsible for feeding the corrected_seed.jsonl into the
    pipeline augmentation phase.
    """
    return asyncio.run(
        _arun_contestations(contestations_path, output_path, config, sync_client, async_client)
    )
