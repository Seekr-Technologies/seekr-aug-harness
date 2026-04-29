from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static


class CommandPreview(Static):
    """Compact command preview panel."""

    DEFAULT_CSS = """
    CommandPreview {
        height: auto;
        margin: 1 0;
        padding: 1 2;
        border: round $accent;
        background: $surface;
    }
    """

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._command = ""

    def compose(self) -> ComposeResult:
        yield Static("Command preview", classes="panel-title")
        yield Static("", id=f"{self.id}-body" if self.id else None, classes="command-text")

    def set_command(self, value: str) -> None:
        self._command = value
        body_id = f"#{self.id}-body" if self.id else ".command-text"
        self.query_one(body_id, Static).update(value)
