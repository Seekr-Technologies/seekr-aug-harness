"""Shared augmentation helpers and legacy agent-trace internals.

The public data-improvement surface lives in top-level phase modules such as
``sf_aug_harness.augment``. This module keeps lower-level helpers used by those
phases plus the dormant agent-trace implementation for a possible future
release.
"""

import argparse
import asyncio
import json
import os
import random
import re
import subprocess
import sys
import time
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import httpx
from dotenv import load_dotenv
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from seekrai import AsyncSeekrFlow, SeekrFlow
from seekrai import error as seekr_error

from sf_aug_harness.engine.runtime_paths import debug_dir
from sf_aug_harness.engine.seeds import load_seed_file

console = Console()

load_dotenv()

# ── Prompt templates ──────────────────────────────────────────────────────────

reranking_prompt = """
╭──────────────────────────────────────────────╮
│ 📨 Inputs                                    │
╰──────────────────────────────────────────────╯
Expected JSON payload with:
• `question`: the end-user question.
• `answer`: the drafted final answer.
• `file_search`: array of tool messages (requests and responses) from file search.
• `web_search`: array of tool messages from web search.
• `top_n`: integer specifying how many most/least relevant items to surface per source.

🎯 Goal
For each source (`file_search`, `web_search`), reorder messages by how well they help verify or improve the provided answer for the given question. Return the `top_n` most relevant and `top_n` least relevant messages, preserving their original structure.

╭──────────────────────────────────────────────╮
│ 🧭 Instructions                               │
╰──────────────────────────────────────────────╯
1. Read the question and answer to understand the information need.
2. Review every message in each source list. Treat a tool request and its immediate response as a single unit—keep them together when ranking.
3. Score relevance using these criteria (higher is better):
   • Directly addresses facts cited (or needed) in the answer.
   • Contains authoritative details that could confirm or refute the answer.
   • Complements missing evidence the user would need.
4. When ties occur, favor newer evidence (later messages) over older ones.
5. Build one ordered array per source:
   • Append the `top_n` highest-scoring units (request + response pairs) first.
   • Then append the `top_n` lowest-scoring units (without duplicating any already selected). If fewer than `top_n` exist, include all remaining units.
6. Do not rewrite message content—return each selected request/response exactly as received (same `role` and `content` fields). Maintain original ordering within each returned pair. Keep the request immediately followed by its response in the list.

╭──────────────────────────────────────────────╮
│ 🧾 Output                                     │
╰──────────────────────────────────────────────╯
Return JSON with this structure:
{
  "file_search": [<message objects ordered as described>],
  "web_search": [<message objects ordered as described>]
}
Ensure request/response pairs remain adjacent inside each list.
"""

cog_prompt = """
You are an advanced question-and-answering system specializing in the given area of expertise, based on the provided context.
Always provide step-by-step reasoning and quote relevant parts of the context using italicized lines prefixed with a source emoji (e.g., 📄 [File Search]: *"...context text..."*, 🌐 [Web Search]: *"...context text..."*). Do not mention or allude to the grounding assistant response in the reasoning.
End your response with a final answer presented as a short block headed by `🎯 Final Answer` followed by a line in the form <ANSWER>: $answer.
The conversation transcript includes a ground truth answer (the final assistant message before your turn); treat it as authoritative and ensure your final answer stays faithful to it.
Use the materials below to ground your reasoning and craft the final response.

Respond in this structure:
1. Step-by-step reasoning that stays tightly linked to the provided evidence and does not reference the grounding assistant response.
2. Supporting quotes, each on its own line in the format 📄 [File Search]: *"...context text..."* or 🌐 [Web Search]: *"...context text..."*, only when they directly reinforce the reasoning.
3. A final two-line block:
🎯 Final Answer
<ANSWER>: $answer.
"""

optimized_reranking_prompt = """
Developer: ┍━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┑
│ 📧 Inputs                                                          │
┕━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┙
Expect a JSON payload with these fields:
• `question`: End-user's question.
• `answer`: Drafted answer.
• `file_search`: Array of tool messages (requests and responses) from file search.
• `web_search`: Array of tool messages from web search.
• `top_n`: Integer specifying how many most/least relevant items to return per source.

🎯 Goal
For each source (`file_search`, `web_search`), reorder messages by their usefulness in verifying or improving the answer for the question. Return the `top_n` most and `top_n` least relevant messages, preserving original structure.

┍━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┑
│ 🧭 Instructions                                                     │
┕━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┙
1. Read `question` and `answer` to understand the information need.
2. For `file_search` and `web_search`, treat each request and its immediate response as a single unit; keep them together when ranking.
3. Score relevance based on:
   • Whether the message directly supports or refutes the answer.
   • If it contains authoritative details.
   • Whether it adds important evidence.
4. In case of ties, prefer newer evidence: use `timestamp` if available, otherwise array order (later = newer).
5. For each source, build an ordered array:
   • List `top_n` most relevant units (request+response) first.
   • Then add `top_n` least relevant, without duplicates. If fewer than `top_n` units, return all.
6. Do not alter message content—return each request/response as received, keeping original fields. Requests without responses should be included alone if relevant.

┍━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┑
│ 🗂️ Output                                                           │
┕━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┙
Return a JSON object in this format:

{
  "file_search": [
    // Ordered array of selected messages from input.
  ],
  "web_search": [
    // Ordered array of selected messages.
  ]
}

Clarifications:
- Each message must include at least:
  • 'role' (e.g., 'tool', 'system')
  • 'content'
  • Any original fields (e.g., 'timestamp')
- Keep request/response pairs adjacent.
- If input for a source is empty, return an empty array for that source.
- If `top_n` exceeds available units, return all without duplication.
- If `top_n` is missing or not a positive integer, return only an 'error' field describing the issue (no results).
- For recency ties, use `timestamp` or array order.

Example results:
{
  "file_search": [
    { "role": "tool", "content": "Request...", "timestamp": "2024-06-21T12:30:00Z" },
    { "role": "tool", "content": "Response...", "timestamp": "2024-06-21T12:30:02Z" }
    // ... more ordered messages ...
  ],
  "web_search": [
    // ... ordered messages ...
  ]
}

Example error output (if top_n missing/invalid):
{
  "error": "Missing or invalid 'top_n'; expected positive integer."
}
"""

optimized_cog_prompt = """
Developer: You are an advanced question-answering system for the specified domain, using only the provided context.

For each response:
1. Present step-by-step reasoning, tightly linked to evidence from the context. Do not mention the grounding assistant response.
2. When quoting relevant material, use italicized lines with appropriate source emojis:
   📄 [File Search]: *"...context text..."*
   🌐 [Web Search]: *"...context text..."*
3. End with a concise block headed by:
🏆 Final Answer
<ANSWER>: $answer

Base your answer strictly on the materials below, and ensure alignment with the latest ground truth answer (the last assistant message before your turn).
"""

# ── Defaults — overridden by CLI arguments ────────────────────────────────────

AGENT_ID = ""
INSTRUCTIONS_PATH = Path("seed_questions.jsonl")
INSTRUCTION_LIMIT = 6000
MODEL = "openai/gpt-oss-120b"
USE_OPTIM_PROMPTS = True
INFERENCE_TIMEOUT = 180.0
INFERENCE_RETRIES = 3
SEARCH_MODE = "both"  # "both", "file", or "web"
CGFT_FORMAT = False


def _make_progress() -> Progress:
    """Return a configured Rich Progress bar."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=40),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    )


def _build_stats_table(counters: dict) -> Table:
    """Build a compact stats table for the live dashboard."""
    table = Table.grid(padding=(0, 2))
    table.add_row(
        f"[green]Success {counters['success']}[/green]",
        f"[red]Failed {counters['failed']}[/red]",
        f"[yellow]Skipped {counters['skipped']}[/yellow]",
    )
    return table


def _config_panel(args, total_questions: int) -> Panel:
    """Build the config header panel."""
    mode = f"async (concurrency: {args.concurrency})" if args.async_mode else "sync"
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold")
    table.add_column()
    table.add_row("Agent", AGENT_ID)
    table.add_row("Model", MODEL)
    table.add_row("Mode", mode)
    table.add_row("Search", SEARCH_MODE)
    table.add_row("Input", f"{args.input}  ({total_questions} questions)")
    table.add_row("Output", f"{args.agent_output} / {args.cot_output}")
    return Panel(table, title="SeekrFlow Augmentation Harness", border_style="blue")


def _summary_panel(counters: dict, elapsed: float, args) -> Panel:
    """Build the summary panel shown after processing."""
    minutes, seconds = divmod(int(elapsed), 60)
    total = counters["success"] + counters["failed"] + counters["skipped"]
    time_str = f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold")
    table.add_column()
    table.add_row("Processed", f"{total} questions in {time_str}")
    table.add_row(
        "Results",
        f"[green]Success {counters['success']}[/green]  ·  "
        f"[red]Failed {counters['failed']}[/red]  ·  "
        f"[yellow]Skipped {counters['skipped']}[/yellow]",
    )
    table.add_row("Output", f"{args.agent_output} / {args.cot_output}")
    return Panel(table, title="Complete", border_style="green")


_HARMONY_TOKEN_RE = re.compile(r"<\|[^|]*\|>")


def strip_harmony_tokens(text: Any) -> Any:
    """Remove Harmony-format special tokens (e.g. <|channel|>) from a string.

    Why: gpt-oss servers tokenize these as structural markers even inside a
    user message's content, producing 400 errors with fabricated roles.
    Applied only to prompt-bound strings; never mutates data written to JSONL.
    """
    return _HARMONY_TOKEN_RE.sub("", text) if isinstance(text, str) else text


_TRANSIENT_EXCEPTIONS: tuple[type, ...] = (
    seekr_error.Timeout,
    seekr_error.APIConnectionError,
    seekr_error.ServiceUnavailableError,
    seekr_error.RateLimitError,
    httpx.TimeoutException,
    httpx.TransportError,
)


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, _TRANSIENT_EXCEPTIONS):
        return True
    if isinstance(exc, seekr_error.APIError):
        status = getattr(exc, "http_status", None)
        return isinstance(status, int) and 500 <= status < 600
    return False


def call_with_retry(fn, *args, label: str, **kwargs):
    """Invoke `fn(*args, **kwargs)` with retry on transient Seekr/httpx errors.

    Retries up to INFERENCE_RETRIES attempts with exponential backoff (2s, 4s).
    Non-retryable errors (4xx, auth, schema) are re-raised immediately.
    """
    attempts = max(1, INFERENCE_RETRIES)
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt >= attempts or not _is_retryable(exc):
                raise
            delay = 2**attempt
            message = str(exc)
            if len(message) > 200:
                message = message[:200] + "…"
            console.log(
                f"[yellow][{label}] attempt {attempt}/{attempts} failed: "
                f"{type(exc).__name__}: {message} — retrying in {delay}s[/yellow]"
            )
            time.sleep(delay)


async def async_call_with_retry(fn, *args, label: str, **kwargs):
    """Async version of call_with_retry. Awaits fn and uses asyncio.sleep for backoff."""
    attempts = max(1, INFERENCE_RETRIES)
    for attempt in range(1, attempts + 1):
        try:
            return await fn(*args, **kwargs)
        except Exception as exc:
            if attempt >= attempts or not _is_retryable(exc):
                raise
            delay = 2**attempt
            message = str(exc)
            if len(message) > 200:
                message = message[:200] + "…"
            console.log(
                f"[yellow][{label}] attempt {attempt}/{attempts} failed: "
                f"{type(exc).__name__}: {message} — retrying in {delay}s[/yellow]"
            )
            await asyncio.sleep(delay)


_seekr_client: SeekrFlow | None = None
_async_seekr_client: AsyncSeekrFlow | None = None


class OnStage(Protocol):
    def __call__(
        self,
        stage: str,
        *,
        counter: str | None = None,
        message: str | None = None,
    ) -> None: ...


def _emit_stage(
    args: Any,
    stage: str,
    *,
    counter: str | None = None,
    message: str | None = None,
) -> None:
    callback = getattr(args, "on_stage", None)
    if callback is not None:
        callback(stage, counter=counter, message=message)


def find_pydantic_ai_messages(
    span_details: Iterable[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Return the first `pydantic_ai.all_messages` entry from nested span data."""

    def recursive_search(obj: Any) -> list[dict[str, Any]] | None:
        # Depth-first search through dictionaries and lists.
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key == "pydantic_ai.all_messages":
                    return value
                result = recursive_search(value)
                if result is not None:
                    return result
        elif isinstance(obj, list):
            for item in obj:
                result = recursive_search(item)
                if result is not None:
                    return result
        return None

    return recursive_search(span_details)


def extract_plan_and_tool_messages(
    messages: Iterable[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    """
    Extract the plan JSON and tool-related messages from a Pydantic-AI message list.

    Returns a tuple containing:
      1. The parsed plan payload (or None if no plan was found or parsed).
      2. A list of simplified tool request/response messages with role and content.

    Handles both structured (tool-call / tool-return) parts and text-form tool
    messages, deduplicating by tool_call_id when both forms exist.
    """
    plan: dict[str, Any] | None = None
    tool_messages: list[dict[str, str]] = []
    # Track tool_call_ids from structured parts to dedup against text forms
    seen_tool_call_ids: set = set()

    for message in messages:
        role = message.get("role")
        parts = message.get("parts", [])

        # First pass: extract structured tool_call / tool_call_response parts
        for part in parts:
            ptype = part.get("type", "")

            if ptype == "tool_call":
                tool_name = part.get("name", "")
                args = part.get("arguments", {})
                tool_call_id = part.get("id")
                if tool_call_id:
                    seen_tool_call_ids.add(tool_call_id)
                payload = json.dumps({"tool_name": tool_name, "args": args})
                tool_messages.append(
                    {
                        "role": "user",
                        "content": f"Tool call request: {payload}",
                    }
                )

            elif ptype == "tool_call_response":
                tool_call_id = part.get("id")
                if tool_call_id:
                    seen_tool_call_ids.add(tool_call_id)
                result = part.get("result", "")
                tool_messages.append(
                    {
                        "role": "assistant",
                        "content": f"Tool call response: {_tool_result_to_str(result)}",
                    }
                )

        # Second pass: extract plan and text-form tool messages
        # Check if this message had structured tool parts (for dedup)
        has_structured_tool_call = any(p.get("type") == "tool_call" for p in parts)
        has_structured_tool_return = any(p.get("type") == "tool_call_response" for p in parts)

        for part in parts:
            if part.get("type") != "text":
                continue

            content = part.get("content", "")
            if not isinstance(content, str):
                continue

            normalized_content = content.lstrip()

            if plan is None and "Plan created:" in normalized_content:
                json_start = normalized_content.find("{")
                json_end = normalized_content.rfind("}")
                if json_start != -1 and json_end != -1 and json_end >= json_start:
                    plan_payload = normalized_content[json_start : json_end + 1]
                    try:
                        plan = json.loads(plan_payload)
                    except json.JSONDecodeError:
                        plan = None

            # Skip text-form tool messages when structured parts already captured them
            if has_structured_tool_call and normalized_content.startswith("Tool call request:"):
                continue
            if has_structured_tool_return and normalized_content.startswith("Tool call response:"):
                continue

            if normalized_content.startswith("Tool call request:") or normalized_content.startswith(
                "Tool call response:"
            ):
                tool_messages.append(
                    {
                        "role": str(role) if role is not None else "",
                        "content": content,
                    }
                )

    return plan, tool_messages


def generate_concise_answer(
    question: str,
    plan: dict[str, Any] | None,
    tool_messages: list[dict[str, str]] | dict[str, list[dict[str, str]]],
    conversation: list[dict[str, str]],
) -> str:
    """Build the prompt and request a concise, well-quoted answer grounded in the run context."""
    plan_text = json.dumps(plan, indent=2) if plan else "No plan was captured."

    def format_messages(messages: Iterable[dict[str, str]]) -> str:
        return "\n".join(
            f"{entry.get('role', '')}: {entry.get('content', '')}"
            for entry in messages
            if isinstance(entry, dict)
        )

    if isinstance(tool_messages, dict):
        sections: list[str] = []
        for label, messages in tool_messages.items():
            if not messages:
                continue
            section_header = f"[{label}]"
            section_body = format_messages(messages)
            if section_body:
                sections.append(f"{section_header}\n{section_body}")
        formatted_tool_messages = (
            "\n\n".join(sections)
            if sections
            else "No tool call requests or responses were recorded."
        )
    else:
        formatted_tool_messages = (
            format_messages(tool_messages)
            if tool_messages
            else "No tool call requests or responses were recorded."
        )
    conversation_text = json.dumps(conversation, indent=2)

    if USE_OPTIM_PROMPTS:
        cog_prompt = optimized_cog_prompt
    # Construct the prompt with imported instruction template
    prompt_input = strip_harmony_tokens(
        f"{cog_prompt.strip()}\n\n"
        "## Question ##\n"
        f"{question}\n\n"
        "## Plan ##\n"
        f"{plan_text}\n\n"
        "## Tool Messages ##\n"
        f"{formatted_tool_messages}\n\n"
        "## Conversation Transcript ##\n"
        f"{conversation_text}"
    )

    response = call_with_retry(
        get_seekr_client().chat.completions.create,
        label="chat.completions.create:concise_answer",
        model=MODEL,
        messages=[{"role": "user", "content": prompt_input}],
        temperature=0.0,
        max_tokens=4096,
    )

    # Return the text of the assistant message
    content = response.choices[0].message.content
    if content is None:
        raise ValueError("generate_concise_answer: model returned None content")
    return content


def _map_pydantic_role(parent_role: str) -> str:
    """Map a pydantic-ai message role to an OpenAI role."""
    if "assistant" in parent_role or "model" in parent_role:
        return "assistant"
    if parent_role == "retry-prompt":
        return "user"
    return "user"


def _tool_result_to_str(result: Any) -> str:
    """Serialize a tool_call_response result (list, dict, or str) to a string."""
    if isinstance(result, str):
        return result
    return json.dumps(result, default=str)


def pydantic_ai_to_openai(messages: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert Pydantic-AI message format to OpenAI Chat Completions format.

    Handles all part types: text, tool_call, tool_call_response, and thinking.
    Structured tool_call / tool_call_response parts take precedence over
    text parts that duplicate them (dedup by prefix).
    """
    converted: list[dict[str, str]] = []

    for msg in messages:
        parent_role = msg.get("role", "")
        parts = msg.get("parts", [])

        # Determine which structured part types are present for dedup
        has_structured_tool_call = any(p.get("type") == "tool_call" for p in parts)
        has_structured_tool_return = any(p.get("type") == "tool_call_response" for p in parts)

        for part in parts:
            ptype = part.get("type", "")

            if ptype == "text":
                content = part.get("content", "")
                if not isinstance(content, str) or not content.strip():
                    continue

                normalized = content.lstrip()

                # Dedup: skip text-form tool messages when structured parts exist
                if has_structured_tool_call and normalized.startswith("Tool call request:"):
                    continue
                if has_structured_tool_return and normalized.startswith("Tool call response:"):
                    continue

                # Role assignment for text parts
                if normalized.startswith("Tool call request:"):
                    role = "user"
                elif normalized.startswith("Tool call response:"):
                    role = "assistant"
                else:
                    role = _map_pydantic_role(parent_role)

                converted.append({"role": role, "content": content})

            elif ptype == "tool_call":
                tool_name = part.get("name", "")
                args = part.get("arguments", {})
                payload = json.dumps({"tool_name": tool_name, "args": args})
                converted.append(
                    {
                        "role": "user",
                        "content": f"Tool call request: {payload}",
                    }
                )

            elif ptype == "tool_call_response":
                result = part.get("result", "")
                converted.append(
                    {
                        "role": "assistant",
                        "content": f"Tool call response: {_tool_result_to_str(result)}",
                    }
                )

            # Skip "thinking" parts silently

    return converted


def _is_tool_message(msg: dict[str, str]) -> bool:
    """Check whether a message is a tool call request or response."""
    content = msg.get("content", "")
    if not isinstance(content, str):
        return False
    normalized = content.lstrip()
    return normalized.startswith("Tool call request:") or normalized.startswith(
        "Tool call response:"
    )


def clean_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """
    Post-process converted messages to fix common trace extraction issues:
    1. Remove messages with empty content.
    2. Deduplicate consecutive identical messages.
    3. Merge consecutive same-role messages ONLY when neither is a tool message.
       Tool messages preserve the alternating user/assistant pattern.
    """
    # Step 1 & 2: remove empties and consecutive duplicates
    deduped: list[dict[str, str]] = []
    for msg in messages:
        content = msg.get("content", "").strip()
        if not content:
            continue
        if deduped and deduped[-1]["role"] == msg["role"] and deduped[-1]["content"] == content:
            continue
        deduped.append(msg)

    # Step 3: merge consecutive same-role messages, but never merge tool messages
    merged: list[dict[str, str]] = []
    for msg in deduped:
        if (
            merged
            and merged[-1]["role"] == msg["role"]
            and not _is_tool_message(merged[-1])
            and not _is_tool_message(msg)
        ):
            merged[-1] = {
                "role": msg["role"],
                "content": merged[-1]["content"] + "\n" + msg["content"],
            }
        else:
            merged.append(dict(msg))

    return merged


def get_seekr_client() -> SeekrFlow:
    """Create or return the shared Seekr client instance."""
    global _seekr_client
    if _seekr_client is not None:
        return _seekr_client

    api_key = os.environ.get("SEEKR_API_KEY")
    if not api_key:
        raise OSError("Missing SEEKR_API_KEY environment variable.")

    _seekr_client = SeekrFlow(
        api_key=api_key,
        timeout=INFERENCE_TIMEOUT,
    )
    return _seekr_client


def get_async_seekr_client() -> AsyncSeekrFlow:
    """Create or return the shared async Seekr client instance."""
    global _async_seekr_client
    if _async_seekr_client is not None:
        return _async_seekr_client

    api_key = os.environ.get("SEEKR_API_KEY")
    if not api_key:
        raise OSError("Missing SEEKR_API_KEY environment variable.")

    _async_seekr_client = AsyncSeekrFlow(
        api_key=api_key,
        timeout=INFERENCE_TIMEOUT,
    )
    return _async_seekr_client


def load_instructions(path: Path) -> list[dict[str, Any]]:
    """Load all parsed JSON instructions from a jsonl file."""
    results = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}") from exc
    return results


def extract_user_question(instruction: dict[str, Any]) -> str | None:
    """Extract the user question text from an instruction payload."""
    messages = instruction.get("messages", [])
    for msg in messages:
        if msg.get("role") == "user":
            return msg.get("content", "").strip()
    return None


def load_completed_questions(*output_paths: Path) -> set:
    """Extract all user questions already present in output JSONL files."""
    completed = set()
    for path in output_paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    for msg in row.get("messages", []):
                        if msg.get("role") == "user":
                            completed.add(msg.get("content", "").strip())
                            break
                except json.JSONDecodeError:
                    continue
    return completed


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def sanitize_messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    """Map stored messages into the format expected by the Seekr responses API."""
    sanitized_messages: list[dict[str, str]] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if not role or content is None:
            continue
        sanitized_messages.append({"role": str(role), "content": str(content)})
    return sanitized_messages


def retain_tool_messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    """
    Keep only messages that are tool call requests or responses.

    The input is expected to follow the OpenAI Chat Completions format.
    """
    filtered_messages: list[dict[str, str]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            continue

        normalized_content = content.lstrip()
        if normalized_content.startswith("Tool call request:") or normalized_content.startswith(
            "Tool call response:"
        ):
            filtered_messages.append(
                {
                    "role": str(message.get("role", "")),
                    "content": content,
                }
            )

    return filtered_messages


def split_search_tool_messages(
    tool_messages: Iterable[dict[str, str]],
) -> dict[str, list[dict[str, str]]]:
    """
    Separate tool messages into file search vs. web search buckets.

    Heuristic: responses containing a \"results\" payload are treated as web search,
    everything else (typically raw document snippets) is treated as file search.
    """
    file_search: list[dict[str, str]] = []
    web_search: list[dict[str, str]] = []
    uncategorized: list[dict[str, str]] = []

    pending_requests: list[dict[str, str]] = []

    for message in tool_messages:
        content = message.get("content", "")
        if not isinstance(content, str):
            continue

        normalized_content = content.lstrip()
        if normalized_content.startswith("Tool call request:"):
            pending_requests.append(message)
            continue

        if normalized_content.startswith("Tool call response:"):
            payload = normalized_content[len("Tool call response:") :].strip()
            target_bucket = (
                web_search if '"results"' in payload or "'results'" in payload else file_search
            )

            if pending_requests:
                target_bucket.extend(pending_requests)
                pending_requests.clear()

            target_bucket.append(message)
            continue

        uncategorized.append(message)

    if pending_requests:
        uncategorized.extend(pending_requests)

    result = {
        "file_search": file_search,
        "web_search": web_search,
        "uncategorized": uncategorized,
    }

    if SEARCH_MODE == "file":
        result["web_search"] = []
    elif SEARCH_MODE == "web":
        result["file_search"] = []

    return result


def extract_question_and_answer(
    messages: Iterable[dict[str, Any]],
) -> tuple[str | None, str | None]:
    """
    Locate the most recent user question and assistant answer in the chat history.

    Skips tool request/response artifacts and returns the raw text for each role.
    """
    question: str | None = None
    answer: str | None = None

    for message in reversed(list(messages)):
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str):
            continue

        normalized_content = content.lstrip()

        if (
            answer is None
            and role == "assistant"
            and not normalized_content.startswith("Tool call response:")
            and not normalized_content.startswith("Plan created:")
        ):
            answer = content
            continue

        if (
            question is None
            and role == "user"
            and not normalized_content.startswith("Tool call request:")
        ):
            question = content
            if answer is not None:
                break

    return question, answer


def _parse_reranking_response(response) -> dict[str, Any]:
    """Extract and parse JSON from a reranking completion response.

    Handles markdown code fences and truncated responses (finish_reason=length).
    """
    choice = response.choices[0] if response.choices else None
    if not choice:
        raise ValueError("Reranking response has no choices")

    finish_reason = getattr(choice, "finish_reason", None)
    content = choice.message.content or ""

    if not content:
        raise ValueError("Reranking response returned empty content")

    # Strip markdown code fences
    stripped = content.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        if first_newline != -1:
            stripped = stripped[first_newline + 1 :]
        if stripped.endswith("```"):
            stripped = stripped[:-3].rstrip()
        content = stripped

    if finish_reason == "length":
        usage = getattr(response, "usage", None)
        completion_tokens = getattr(usage, "completion_tokens", "?") if usage else "?"
        console.log(
            f"[yellow]Reranking response truncated (finish_reason=length, "
            f"completion_tokens={completion_tokens}) — response too long for max_tokens[/yellow]"
        )
        raise ValueError("Reranking response truncated (finish_reason=length)")

    try:
        return json.loads(content)
    except (json.JSONDecodeError, TypeError) as exc:
        preview = content[:300] if len(content) > 300 else content
        raise ValueError(f"Reranking response is not valid JSON: {preview!r}") from exc


def prepare_reranking_messages(
    reranking_prompt: str,
    question: str | None,
    answer: str | None,
    file_search: list[dict[str, str]],
    web_search: list[dict[str, str]],
    top_n: int,
) -> dict[str, list[dict[str, str]]]:
    """
    Call the OpenAI client to rerank tool messages for each source.
    Skips the LLM call entirely when both sources are empty.
    """
    if not file_search and not web_search:
        return {"file_search": [], "web_search": []}

    def _sanitize_messages(msgs: Iterable[dict[str, str]]) -> list[dict[str, str]]:
        return [
            {"role": m.get("role", ""), "content": strip_harmony_tokens(m.get("content", ""))}
            for m in msgs
        ]

    payload = {
        "question": strip_harmony_tokens(question or ""),
        "answer": strip_harmony_tokens(answer or ""),
        "file_search": _sanitize_messages(file_search),
        "web_search": _sanitize_messages(web_search),
        "top_n": top_n,
    }

    if USE_OPTIM_PROMPTS:
        reranking_prompt = optimized_reranking_prompt

    messages = [
        {"role": "system", "content": reranking_prompt},
        {"role": "user", "content": json.dumps(payload)},
    ]

    response = call_with_retry(
        get_seekr_client().chat.completions.create,
        label="chat.completions.create:reranking",
        model=MODEL,
        messages=messages,
        temperature=0,
        response_format={"type": "json_object"},
    )

    content = _parse_reranking_response(response)
    return {
        "file_search": content.get("file_search", []),
        "web_search": content.get("web_search", []),
    }


def replace_tool_messages(
    original_messages: Iterable[dict[str, Any]],
    reranked_file_messages: Iterable[dict[str, Any]],
    reranked_web_messages: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Return a new chat history where tool messages are replaced with reranked data.

    Non-tool messages keep their original order. The reranked tool entries are
    inserted at the position of the first tool message encountered (or appended
    if none existed).
    """
    combined_reranked: list[dict[str, Any]] = [
        {"role": msg.get("role", ""), "content": msg.get("content", "")}
        for msg in list(reranked_file_messages) + list(reranked_web_messages)
        if isinstance(msg.get("content"), str)
    ]

    if not combined_reranked:
        return [dict(message) for message in original_messages]

    updated_messages: list[dict[str, Any]] = []
    inserted = False

    for message in original_messages:
        content = message.get("content")
        if isinstance(content, str):
            normalized_content = content.lstrip()
            if normalized_content.startswith("Tool call request:") or normalized_content.startswith(
                "Tool call response:"
            ):
                if not inserted:
                    updated_messages.extend(combined_reranked)
                    inserted = True
                continue

        updated_messages.append(dict(message))

    if not inserted:
        updated_messages.extend(combined_reranked)

    return updated_messages


def extract_document_chunks(tool_messages: list[dict[str, str]]) -> list[str]:
    """Extract document content from tool call responses into clean text chunks."""
    chunks = []
    for msg in tool_messages:
        content = msg.get("content", "")
        if not isinstance(content, str):
            continue
        normalized = content.lstrip()
        if normalized.startswith("Tool call response:"):
            payload = normalized[len("Tool call response:") :].strip()
            if payload:
                chunks.append(payload)
    return chunks


def to_cgft_format(
    system_prompt: str,
    question: str,
    cot_answer: str,
    reranked_tool_messages: dict[str, list[dict[str, str]]],
) -> list[dict[str, str]]:
    """Convert conversation-style output to CGFT format: [system + docs, question, CoT answer].

    Produces a 3-message chat: system (with documents embedded), user question, assistant CoT answer.
    """
    all_tool_msgs = reranked_tool_messages.get("file_search", [])
    chunks = extract_document_chunks(all_tool_msgs)

    # Build context block
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(f'<document index="{i}">\n{chunk}\n</document>')
    context_block = "\n\n".join(context_parts) if context_parts else "No documents retrieved."

    system_with_context = f"{system_prompt}\n\n## Retrieved Documents\n{context_block}"

    return [
        {"role": "system", "content": system_with_context},
        {"role": "user", "content": question},
        {"role": "assistant", "content": cot_answer},
    ]


def run_agent(
    instruction: dict[str, Any],
    debug: bool = False,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Execute the pre-created Seekr agent against a message history."""
    if not AGENT_ID:
        raise OSError("Missing SEEKR_AGENT_ID environment variable.")

    messages = sanitize_messages(instruction.get("messages", []))
    if not messages:
        raise ValueError("Instruction payload does not contain any messages.")

    client = get_seekr_client()
    thread = call_with_retry(
        client.agents.threads.create,
        label="threads.create",
        agent_id=AGENT_ID,
        input=messages,
    )

    # Prefer the second instruction entry when present; otherwise fall back to the last sanitized message.
    user_content = instruction.get("messages", [{}])
    user_text = (
        user_content[1]["content"]
        if len(user_content) > 1 and "content" in user_content[1]
        else messages[-1]["content"]
    )

    call_with_retry(
        client.agents.threads.create_message,
        label="threads.create_message",
        thread_id=thread.id,
        role="user",
        content=user_text,
    )

    run = call_with_retry(
        client.agents.runs.run,
        label="runs.run",
        agent_id=AGENT_ID,
        thread_id=thread.id,
        stream=False,
    )

    run_id = run.run_id
    console.log(f"Run started [dim]{run_id}[/dim]")

    while True:
        run = call_with_retry(
            client.agents.runs.retrieve,
            run_id,
            label="runs.retrieve",
            thread_id=thread.id,
        )
        if run.status in ["completed"]:
            time.sleep(1)
            break
        time.sleep(1)

    # Retrieve trace details so we can reconstruct the tool message history.
    # Spans can lag behind run.status == "completed"; retry if pydantic_ai
    # messages haven't been indexed yet OR if a transient error fires.
    span_details: list[Any] = []
    pydantic_messages: list[dict[str, Any]] | None = None
    for attempt in range(INFERENCE_RETRIES):
        try:
            trace = call_with_retry(
                client.observability.query_spans,
                label="observability.query_spans",
                agent_id=AGENT_ID,
                run_id=run_id,
            )
            span_details = []
            for span in trace.spans:
                span_id = span.get("span_id")
                span_detail = call_with_retry(
                    client.observability.retrieve_span,
                    label="observability.retrieve_span",
                    span_id=span_id,
                )
                span_details.append(span_detail)

            pydantic_messages = find_pydantic_ai_messages(span_details)
            if pydantic_messages:
                break
        except Exception as exc:
            console.log(
                f"[yellow][span-fetch] outer attempt {attempt + 1}/{INFERENCE_RETRIES} "
                f"raised {type(exc).__name__}: {exc}[/yellow]"
            )
            if attempt >= INFERENCE_RETRIES - 1:
                raise

        if attempt < INFERENCE_RETRIES - 1:
            delay = 2 ** (attempt + 1)
            console.log(
                f"[yellow][span-fetch] attempt {attempt + 1}/{INFERENCE_RETRIES}: "
                f"pydantic_ai trace not found — retrying in {delay}s[/yellow]"
            )
            time.sleep(delay)

    if debug:
        debug_path = debug_dir() / "spans_debug.json"
        with debug_path.open("w", encoding="utf-8") as fh:
            # span_detail objects may not be plain dicts — try model_dump first
            serializable = []
            for sd in span_details:
                try:
                    serializable.append(sd.model_dump())
                except AttributeError:
                    serializable.append(sd if isinstance(sd, dict) else str(sd))
            json.dump(serializable, fh, indent=2, default=str)
        console.log(f"[dim]Debug: raw span data written to {debug_path}[/dim]")

    today = date.today()
    date_message = f"The current date is {today}. Do not provide the plan back to the user "
    # Combine the dynamic date reminder with the stored system instructions for the agent.
    agent_record = call_with_retry(
        client.agents.retrieve,
        AGENT_ID,
        label="agents.retrieve",
    )
    system_instructions = date_message + agent_record.instructions
    prepend_message = {"role": "system", "content": system_instructions}

    if not pydantic_messages:
        raise ValueError("No pydantic_ai messages found in trace data.")

    openai_messages = pydantic_ai_to_openai(pydantic_messages)
    openai_messages = [prepend_message, *openai_messages]

    # Clean up duplicates, empties, and consecutive same-role messages.
    openai_messages = [openai_messages[0], *clean_messages(openai_messages[1:])]

    plan, tool_messages = extract_plan_and_tool_messages(pydantic_messages)
    tool_messages_split = split_search_tool_messages(tool_messages)
    question, answer = extract_question_and_answer(openai_messages)
    try:
        reranked_tool_messages = prepare_reranking_messages(
            reranking_prompt,
            question,
            answer,
            tool_messages_split["file_search"],
            tool_messages_split["web_search"],
            3,
        )
    except (ValueError, Exception) as exc:
        console.log(f"[yellow]Reranking failed: {exc} — using original tool messages[/yellow]")
        reranked_tool_messages = {
            "file_search": tool_messages_split["file_search"],
            "web_search": tool_messages_split["web_search"],
        }
    final_messages = replace_tool_messages(
        openai_messages, reranked_tool_messages["file_search"], reranked_tool_messages["web_search"]
    )

    try:
        final_answer = generate_concise_answer(
            question=user_text,
            plan=plan,
            tool_messages=reranked_tool_messages,
            conversation=final_messages,
        )
    except ValueError as exc:
        console.log(
            f"[yellow]generate_concise_answer failed: {exc} — falling back to agent trace answer[/yellow]"
        )
        final_answer = answer or "No answer could be generated."

    updated_open_messages = openai_messages.copy()
    updated_open_messages[-1]["content"] = final_answer

    if CGFT_FORMAT:
        system_prompt = openai_messages[0]["content"] if openai_messages else ""
        cgft_messages = to_cgft_format(
            system_prompt=system_prompt,
            question=user_text,
            cot_answer=final_answer,
            reranked_tool_messages=reranked_tool_messages,
        )
        return openai_messages, cgft_messages

    return openai_messages, updated_open_messages


def validate_training_row(row: dict[str, Any]) -> bool:
    """Check that a training row has valid, non-empty messages ending with assistant."""
    messages = row.get("messages", [])
    if len(messages) < 3:
        return False
    for msg in messages:
        content = msg.get("content")
        if not content or not isinstance(content, str) or not content.strip():
            return False
    if messages[-1].get("role") != "assistant":
        return False
    return True


async def async_generate_concise_answer(
    question: str,
    plan: dict[str, Any] | None,
    tool_messages: list[dict[str, str]] | dict[str, list[dict[str, str]]],
    conversation: list[dict[str, str]],
) -> str:
    """Async version of generate_concise_answer."""
    plan_text = json.dumps(plan, indent=2) if plan else "No plan was captured."

    def format_messages(messages: Iterable[dict[str, str]]) -> str:
        return "\n".join(
            f"{entry.get('role', '')}: {entry.get('content', '')}"
            for entry in messages
            if isinstance(entry, dict)
        )

    if isinstance(tool_messages, dict):
        sections: list[str] = []
        for label, messages in tool_messages.items():
            if not messages:
                continue
            section_header = f"[{label}]"
            section_body = format_messages(messages)
            if section_body:
                sections.append(f"{section_header}\n{section_body}")
        formatted_tool_messages = (
            "\n\n".join(sections)
            if sections
            else "No tool call requests or responses were recorded."
        )
    else:
        formatted_tool_messages = (
            format_messages(tool_messages)
            if tool_messages
            else "No tool call requests or responses were recorded."
        )
    conversation_text = json.dumps(conversation, indent=2)

    if USE_OPTIM_PROMPTS:
        _cog_prompt = optimized_cog_prompt
    else:
        _cog_prompt = cog_prompt

    prompt_input = strip_harmony_tokens(
        f"{_cog_prompt.strip()}\n\n"
        "## Question ##\n"
        f"{question}\n\n"
        "## Plan ##\n"
        f"{plan_text}\n\n"
        "## Tool Messages ##\n"
        f"{formatted_tool_messages}\n\n"
        "## Conversation Transcript ##\n"
        f"{conversation_text}"
    )

    response = await async_call_with_retry(
        get_async_seekr_client().chat.completions.create,
        label="chat.completions.create:concise_answer",
        model=MODEL,
        messages=[{"role": "user", "content": prompt_input}],
        temperature=0.0,
        max_tokens=4096,
    )

    content = response.choices[0].message.content
    if content is None:
        raise ValueError("async_generate_concise_answer: model returned None content")
    return content


async def async_prepare_reranking_messages(
    reranking_prompt_text: str,
    question: str | None,
    answer: str | None,
    file_search: list[dict[str, str]],
    web_search: list[dict[str, str]],
    top_n: int,
) -> dict[str, list[dict[str, str]]]:
    """Async version of prepare_reranking_messages."""
    if not file_search and not web_search:
        return {"file_search": [], "web_search": []}

    def _sanitize_messages(msgs: Iterable[dict[str, str]]) -> list[dict[str, str]]:
        return [
            {"role": m.get("role", ""), "content": strip_harmony_tokens(m.get("content", ""))}
            for m in msgs
        ]

    payload = {
        "question": strip_harmony_tokens(question or ""),
        "answer": strip_harmony_tokens(answer or ""),
        "file_search": _sanitize_messages(file_search),
        "web_search": _sanitize_messages(web_search),
        "top_n": top_n,
    }

    prompt = optimized_reranking_prompt if USE_OPTIM_PROMPTS else reranking_prompt_text

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(payload)},
    ]

    response = await async_call_with_retry(
        get_async_seekr_client().chat.completions.create,
        label="chat.completions.create:reranking",
        model=MODEL,
        messages=messages,
        temperature=0,
        response_format={"type": "json_object"},
    )

    content = _parse_reranking_response(response)
    return {
        "file_search": content.get("file_search", []),
        "web_search": content.get("web_search", []),
    }


async def async_run_agent(
    instruction: dict[str, Any],
    debug: bool = False,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Async version of run_agent."""
    if not AGENT_ID:
        raise OSError("Missing SEEKR_AGENT_ID environment variable.")

    messages = sanitize_messages(instruction.get("messages", []))
    if not messages:
        raise ValueError("Instruction payload does not contain any messages.")

    client = get_async_seekr_client()
    thread = await async_call_with_retry(
        client.agents.threads.create,
        label="threads.create",
        agent_id=AGENT_ID,
        input=messages,
    )

    user_content = instruction.get("messages", [{}])
    user_text = (
        user_content[1]["content"]
        if len(user_content) > 1 and "content" in user_content[1]
        else messages[-1]["content"]
    )

    await async_call_with_retry(
        client.agents.threads.create_message,
        label="threads.create_message",
        thread_id=thread.id,
        role="user",
        content=user_text,
    )

    run = await async_call_with_retry(
        client.agents.runs.run,
        label="runs.run",
        agent_id=AGENT_ID,
        thread_id=thread.id,
        stream=False,
    )

    run_id = run.run_id
    console.log(f"✓ Run started     → {run_id}")

    while True:
        run = await async_call_with_retry(
            client.agents.runs.retrieve,
            run_id,
            label="runs.retrieve",
            thread_id=thread.id,
        )
        if run.status in ["completed"]:
            await asyncio.sleep(1)
            break
        await asyncio.sleep(1)

    # Retrieve trace details — spans can lag behind run completion
    span_details: list[Any] = []
    pydantic_messages: list[dict[str, Any]] | None = None
    for attempt in range(INFERENCE_RETRIES):
        try:
            trace = await async_call_with_retry(
                client.observability.query_spans,
                label="observability.query_spans",
                agent_id=AGENT_ID,
                run_id=run_id,
            )
            span_details = []

            async def _fetch_span(span):
                span_id = span.get("span_id")
                return await async_call_with_retry(
                    client.observability.retrieve_span,
                    label="observability.retrieve_span",
                    span_id=span_id,
                )

            span_details = await asyncio.gather(*[_fetch_span(s) for s in trace.spans])
            span_details = list(span_details)

            pydantic_messages = find_pydantic_ai_messages(span_details)
            if pydantic_messages:
                break
        except Exception as exc:
            console.log(
                f"[yellow][span-fetch] outer attempt {attempt + 1}/{INFERENCE_RETRIES} "
                f"raised {type(exc).__name__}: {exc}[/yellow]"
            )
            if attempt >= INFERENCE_RETRIES - 1:
                raise

        if attempt < INFERENCE_RETRIES - 1:
            delay = 2 ** (attempt + 1)
            console.log(
                f"[yellow][span-fetch] attempt {attempt + 1}/{INFERENCE_RETRIES}: "
                f"pydantic_ai trace not found — retrying in {delay}s[/yellow]"
            )
            await asyncio.sleep(delay)

    if debug:
        debug_path = debug_dir() / "spans_debug.json"
        with debug_path.open("w", encoding="utf-8") as fh:
            serializable = []
            for sd in span_details:
                try:
                    serializable.append(sd.model_dump())
                except AttributeError:
                    serializable.append(sd if isinstance(sd, dict) else str(sd))
            json.dump(serializable, fh, indent=2, default=str)
        console.log(f"[dim]Debug: raw span data written to {debug_path}[/dim]")

    today = date.today()
    date_message = f"The current date is {today}. Do not provide the plan back to the user "
    agent_record = await async_call_with_retry(
        client.agents.retrieve,
        AGENT_ID,
        label="agents.retrieve",
    )
    system_instructions = date_message + agent_record.instructions
    prepend_message = {"role": "system", "content": system_instructions}

    if not pydantic_messages:
        raise ValueError("No pydantic_ai messages found in trace data.")

    openai_messages = pydantic_ai_to_openai(pydantic_messages)
    openai_messages = [prepend_message, *openai_messages]
    openai_messages = [openai_messages[0], *clean_messages(openai_messages[1:])]

    plan, tool_messages = extract_plan_and_tool_messages(pydantic_messages)
    tool_messages_split = split_search_tool_messages(tool_messages)
    question, answer = extract_question_and_answer(openai_messages)
    try:
        reranked_tool_messages = await async_prepare_reranking_messages(
            reranking_prompt,
            question,
            answer,
            tool_messages_split["file_search"],
            tool_messages_split["web_search"],
            3,
        )
    except (ValueError, Exception) as exc:
        console.log(f"[yellow]Reranking failed: {exc} — using original tool messages[/yellow]")
        reranked_tool_messages = {
            "file_search": tool_messages_split["file_search"],
            "web_search": tool_messages_split["web_search"],
        }
    final_messages = replace_tool_messages(
        openai_messages,
        reranked_tool_messages["file_search"],
        reranked_tool_messages["web_search"],
    )

    try:
        final_answer = await async_generate_concise_answer(
            question=user_text,
            plan=plan,
            tool_messages=reranked_tool_messages,
            conversation=final_messages,
        )
    except ValueError as exc:
        console.log(
            f"[yellow]async_generate_concise_answer failed: {exc} — falling back to agent trace answer[/yellow]"
        )
        final_answer = answer or "No answer could be generated."

    updated_open_messages = openai_messages.copy()
    updated_open_messages[-1]["content"] = final_answer

    if CGFT_FORMAT:
        system_prompt = openai_messages[0]["content"] if openai_messages else ""
        cgft_messages = to_cgft_format(
            system_prompt=system_prompt,
            question=user_text,
            cot_answer=final_answer,
            reranked_tool_messages=reranked_tool_messages,
        )
        return openai_messages, cgft_messages

    return openai_messages, updated_open_messages


async def async_main(
    args: argparse.Namespace,
    instructions_to_run: list[dict[str, Any]],
    agent_output: Path,
    cot_output: Path,
) -> dict:
    """Process questions concurrently with bounded parallelism. Returns counters."""
    semaphore = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()
    counters = {"success": 0, "failed": 0, "skipped": 0}
    total = min(len(instructions_to_run), args.limit)

    progress = _make_progress()
    task_id = progress.add_task("Processing", total=total)

    async def process_one(index: int, instruction: dict[str, Any]) -> None:
        async with semaphore:
            try:
                m_1, m_2 = await async_run_agent(instruction, debug=args.debug)
            except Exception as exc:
                console.log(
                    f"[red]async_run_agent failed on instruction {index}: {type(exc).__name__}: {exc}[/red]"
                )
                counters["failed"] += 1
                progress.advance(task_id)
                return

            messages_m1 = {"messages": m_1}
            messages_m2 = {"messages": m_2}

            if not validate_training_row(messages_m1) or not validate_training_row(messages_m2):
                console.log(
                    f"[yellow]Skipping instruction {index}: training row failed validation[/yellow]"
                )
                counters["skipped"] += 1
                progress.advance(task_id)
                return

            async with write_lock:
                with open(agent_output, "a", encoding="utf-8") as f1:
                    f1.write(json.dumps(messages_m1) + "\n")
                with open(cot_output, "a", encoding="utf-8") as f2:
                    f2.write(json.dumps(messages_m2) + "\n")

            counters["success"] += 1
            progress.advance(task_id)

    with Live(
        Group(progress, _build_stats_table(counters)), console=console, refresh_per_second=4
    ) as live:

        async def refresh_live():
            while not progress.finished:
                live.update(Group(progress, _build_stats_table(counters)))
                await asyncio.sleep(0.25)

        refresh_task = asyncio.create_task(refresh_live())

        tasks = [
            process_one(i, inst) for i, inst in enumerate(instructions_to_run) if i < args.limit
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                console.log(
                    f"[red]Task {i} raised an unhandled exception: {type(result).__name__}: {result}[/red]"
                )
                counters["failed"] += 1

        refresh_task.cancel()
        try:
            await refresh_task
        except asyncio.CancelledError:
            pass
        live.update(Group(progress, _build_stats_table(counters)))

    return counters


def _read_first_system_message(path: Path) -> str | None:
    """Return the first row's messages[0].content if it's a system message, else None."""
    with path.open("r", encoding="utf-8") as f:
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


def _auto_generate_system_prompt(base_path: Path) -> str:
    """Read base's first system message and call seekrai.data_jobs.generate_system_prompt()
    with that content as instructions. Raises if the base has no row-0 system message."""
    instructions = _read_first_system_message(base_path)
    if instructions is None:
        raise RuntimeError(
            f"--system-prompt not provided and {base_path} has no system message in its "
            f"first row to auto-generate from."
        )
    client = get_seekr_client()
    resp = client.data_jobs.generate_system_prompt(instructions=instructions)
    return resp.system_prompt


def _load_seed_items(seed_path: Path) -> list[dict[str, Any]]:
    """Load GT seed records from either JSON or JSONL.

    Accepts three shapes:
      - JSON object with a top-level "questions" array
      - JSON array of records ([{...}, {...}, ...])
      - JSONL with one record per line
    """
    return list(load_seed_file(seed_path))


def _normalized_seed_question(text: str) -> str:
    """Normalize a seed question for exact holdout checks."""
    return " ".join(text.strip().casefold().split())


def _seed_question_keys(items: Iterable[dict[str, Any]]) -> set[str]:
    return {
        key for item in items if (key := _normalized_seed_question(str(item.get("question") or "")))
    }


def _is_zero_expansion(args: argparse.Namespace) -> bool:
    return (
        args.in_domain_density == 0
        and args.adjacent_density == 0
        and args.oos_density == 0
        and args.fresh_oos == 0
    )


def _row_user_question_key(row: dict[str, Any]) -> str | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            return _normalized_seed_question(str(message.get("content") or ""))
    return None


def _expand_seed(
    seed_path: Path,
    *,
    paraphrase_model: str = "openai/gpt-oss-120b",
    in_domain_density: int = 100,
    adjacent_density: int = 100,
    oos_density: int = 40,
    fresh_oos: int = 200,
) -> tuple[Path, Path]:
    """Wrap each GT seed row as JSON, then shell out to
    the package paraphrase generator to expand each row into paraphrased Q-A pairs.

    Each seed row is normalized to the GT schema. ``domain`` and ``question``
    are always required; ``ground_truth`` and ``key_facts`` are required for
    in-domain and adjacent-domain rows.

    Accepts the seed file as either JSON ({questions: [...]} or [...]) or
    JSONL (one record per line); see _load_seed_items.

    Returns (augmented_jsonl_path, tmp_dir_to_remove). Caller cleans up tmp_dir.
    """
    import tempfile as _tempfile

    items = _load_seed_items(seed_path)

    tmp_dir = Path(_tempfile.mkdtemp(prefix="sf-aug-"))
    tmp_output_dir = tmp_dir / "out"
    tmp_output_dir.mkdir()

    if in_domain_density == 0 and adjacent_density == 0 and oos_density == 0 and fresh_oos == 0:
        empty = tmp_output_dir / "empty.jsonl"
        empty.write_text("")
        console.log(
            "[ground-truth-pairs] all expansion densities are zero; skipping paraphrase generation"
        )
        return empty, tmp_dir

    if not items:
        empty = tmp_output_dir / "empty.jsonl"
        empty.write_text("")
        return empty, tmp_dir

    tmp_gt_json = tmp_dir / "seed-as-gt.json"
    gt_json = {"metadata": {"generated_from": str(seed_path)}, "questions": items}
    tmp_gt_json.write_text(json.dumps(gt_json, indent=2))

    console.log(
        f"[ground-truth-pairs] expanding {len(items)} seed item(s) via "
        f"paraphrase generation (this can take several hours at default densities)"
    )

    cmd = [
        sys.executable,
        "-m",
        "sf_aug_harness.engine.build_gt_aug",
        "--gt-path",
        str(tmp_gt_json),
        "--output-dir",
        str(tmp_output_dir),
        "--model",
        paraphrase_model,
        "--in-domain-density",
        str(in_domain_density),
        "--adjacent-density",
        str(adjacent_density),
        "--oos-density",
        str(oos_density),
        "--fresh-oos",
        str(fresh_oos),
    ]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(
            f"sf_aug_harness.engine.build_gt_aug exited {result.returncode}; "
            f"check stderr above. Tmp dir: {tmp_dir}"
        )

    augmented_files = sorted(tmp_output_dir.glob("*-gt-augmented.jsonl"))
    if not augmented_files:
        raise RuntimeError(
            f"sf_aug_harness.engine.build_gt_aug produced no *-gt-augmented.jsonl in {tmp_output_dir}"
        )
    return augmented_files[-1], tmp_dir


def run_agent_trace(args: Any, *, argv: list[str] | None = None) -> int:
    """Run dormant Mode 3 agent-trace capture from a caller-provided args object."""
    global \
        AGENT_ID, \
        MODEL, \
        USE_OPTIM_PROMPTS, \
        INFERENCE_TIMEOUT, \
        INFERENCE_RETRIES, \
        SEARCH_MODE, \
        CGFT_FORMAT

    if not args.agent_id:
        console.log("[red]agent_id is required for dormant agent-trace runs[/red]")
        return 2
    _emit_stage(args, "Setting up", message="loading instructions and configuring agent trace run")
    AGENT_ID = args.agent_id
    MODEL = args.model
    USE_OPTIM_PROMPTS = not args.no_optim_prompts
    CGFT_FORMAT = args.cgft_format
    # If --cgft-format is set and user explicitly passed --search-mode web/both, error out.
    # If --cgft-format is set without explicit --search-mode, auto-set to "file".
    user_set_search_mode = "--search-mode" in (argv if argv is not None else sys.argv[1:])
    if CGFT_FORMAT and user_set_search_mode and args.search_mode != "file":
        console.log(
            "[red]--cgft-format requires --search-mode file. CGFT format only supports file search.[/red]"
        )
        return 2
    SEARCH_MODE = "file" if CGFT_FORMAT else args.search_mode
    INFERENCE_TIMEOUT = args.inference_timeout
    INFERENCE_RETRIES = args.inference_retries

    instructions_path = Path(args.input)
    agent_output = Path(args.agent_output)
    cot_output = Path(args.cot_output)

    if not instructions_path.exists():
        raise FileNotFoundError(f"Expected instructions file missing: {instructions_path}")

    all_instructions = load_instructions(instructions_path)

    if args.sample > 0:
        # Filter out questions already completed in previous runs
        already_done = load_completed_questions(agent_output, cot_output)
        console.log(
            f"[yellow]Found {len(already_done)} already-completed questions in output files[/yellow]"
        )

        available = [
            inst for inst in all_instructions if extract_user_question(inst) not in already_done
        ]
        console.log(
            f"[yellow]{len(available)} new questions available out of {len(all_instructions)} total[/yellow]"
        )

        sample_size = min(args.sample, len(available))
        if sample_size == 0:
            console.log("[red]No new questions to sample.[/red]")
            return
        random.Random(args.sample_seed).shuffle(available)
        instructions_to_run = available[:sample_size]
        console.log(
            f"[yellow]Sampled {len(instructions_to_run)} questions (seed={args.sample_seed})[/yellow]"
        )
    else:
        instructions_to_run = all_instructions
        agent_entries = count_lines(agent_output)
        cot_entries = count_lines(cot_output)
        completed = min(agent_entries, cot_entries)
        if agent_entries != cot_entries:
            console.log(
                "[red]Output files are out of sync; rerunning from earliest missing instruction.[/red]"
            )
        if completed:
            console.log(f"[yellow]Resuming from instruction {completed}[/yellow]")
        instructions_to_run = instructions_to_run[completed:]

    total = min(len(instructions_to_run), args.limit)
    console.print(_config_panel(args, total))
    t0 = time.monotonic()

    if args.async_mode:
        _emit_stage(
            args,
            "Querying agent",
            counter=f"0/{total}",
            message="processing questions asynchronously",
        )
        counters = asyncio.run(async_main(args, instructions_to_run, agent_output, cot_output))
        elapsed = time.monotonic() - t0
        console.print(_summary_panel(counters, elapsed, args))
        _emit_stage(
            args, "Done", counter=str(counters["success"]), message="agent trace run complete"
        )
        return 0

    counters = {"success": 0, "failed": 0, "skipped": 0}
    _emit_stage(args, "Querying agent", counter=f"0/{total}", message="processing questions")
    with _make_progress() as progress:
        task_id = progress.add_task("Processing", total=total)
        for index, instruction in enumerate(instructions_to_run):
            if index >= args.limit:
                break
            try:
                m_1, m_2 = run_agent(instruction, debug=args.debug)
            except Exception as exc:
                console.log(
                    f"[red]run_agent failed on instruction {index}: {type(exc).__name__}: {exc}[/red]"
                )
                counters["failed"] += 1
                progress.advance(task_id)
                continue

            messages_m1 = {"messages": m_1}
            messages_m2 = {"messages": m_2}

            if not validate_training_row(messages_m1) or not validate_training_row(messages_m2):
                console.log(
                    f"[yellow]Skipping instruction {index}: training row failed validation[/yellow]"
                )
                counters["skipped"] += 1
                progress.advance(task_id)
                continue

            with open(agent_output, "a", encoding="utf-8") as f1:
                f1.write(json.dumps(messages_m1) + "\n")

            with open(cot_output, "a", encoding="utf-8") as f2:
                f2.write(json.dumps(messages_m2) + "\n")

            counters["success"] += 1
            progress.advance(task_id)
            _emit_stage(args, "Querying agent", counter=f"{counters['success']}/{total}")

    elapsed = time.monotonic() - t0
    console.print(_summary_panel(counters, elapsed, args))
    _emit_stage(args, "Done", counter=str(counters["success"]), message="agent trace run complete")
    return 0
