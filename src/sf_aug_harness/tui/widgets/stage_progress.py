from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

from textual.widgets import Static


StageState = Literal["pending", "running", "done", "failed"]


@dataclass
class Stage:
    name: str
    state: StageState = "pending"
    started_at: float | None = None
    elapsed: float = 0.0
    counter: str = ""
    message: str = ""


class StageProgress(Static):
    """Compact phase-level progress display for future live workflows."""

    SYMBOLS = {
        "pending": "○",
        "running": "⠋",
        "done": "✓",
        "failed": "✗",
    }

    def __init__(self, stages: list[str], *, id: str | None = None) -> None:
        super().__init__(id=id)
        self.stages = {name: Stage(name=name) for name in stages}

    def on_mount(self) -> None:
        self._render()

    def start(self, name: str, *, counter: str = "", message: str = "") -> None:
        stage = self.stages[name]
        stage.state = "running"
        stage.started_at = time.monotonic()
        stage.counter = counter
        stage.message = message
        self._render()

    def update_stage(self, name: str, *, counter: str = "", message: str = "") -> None:
        stage = self.stages[name]
        if counter:
            stage.counter = counter
        if message:
            stage.message = message
        self._render()

    def complete(self, name: str, *, message: str = "") -> None:
        self._finish(name, "done", message=message)

    def fail(self, name: str, *, message: str = "") -> None:
        self._finish(name, "failed", message=message)

    def _finish(self, name: str, state: StageState, *, message: str = "") -> None:
        stage = self.stages[name]
        if stage.started_at is not None:
            stage.elapsed += time.monotonic() - stage.started_at
            stage.started_at = None
        stage.state = state
        if message:
            stage.message = message
        self._render()

    def _elapsed_text(self, stage: Stage) -> str:
        elapsed = stage.elapsed
        if stage.started_at is not None:
            elapsed += time.monotonic() - stage.started_at
        if elapsed <= 0:
            return "-"
        minutes, seconds = divmod(int(elapsed), 60)
        return f"{minutes}:{seconds:02d}"

    def _render(self) -> None:
        rows = []
        for stage in self.stages.values():
            symbol = self.SYMBOLS[stage.state]
            tail = " ".join(part for part in [self._elapsed_text(stage), stage.counter, stage.message] if part)
            rows.append(f"{symbol} {stage.name:<24} {tail}")
        self.update("\n".join(rows))
