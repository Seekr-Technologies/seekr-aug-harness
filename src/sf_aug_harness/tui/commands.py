from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class WorkflowPayload:
    """Data passed from forms to the preview dashboard."""

    title: str
    summary: list[tuple[str, str]]
    command: str
    note: str


def command(parts: Iterable[str]) -> str:
    return shlex.join([part for part in parts if part != ""])


def split_items(value: str) -> list[str]:
    raw_items = value.replace(",", " ").split()
    return [item.strip() for item in raw_items if item.strip()]


def append_option(parts: list[str], flag: str, value: object | None) -> None:
    text = "" if value is None else str(value).strip()
    if text:
        parts.extend([flag, text])


def append_flag(parts: list[str], flag: str, enabled: bool) -> None:
    if enabled:
        parts.append(flag)


def visible_summary(items: Iterable[tuple[str, object | None]]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for label, value in items:
        if isinstance(value, bool):
            text = "Yes" if value else "No"
        else:
            text = "" if value is None else str(value).strip()
        if text:
            rows.append((label, text))
    return rows
