from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Container, Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Label, Static

from sf_aug_harness.tui.commands import WorkflowPayload


class WorkflowDashboardScreen(Screen[None]):
    """Review screen for collected workflow settings."""

    BINDINGS = [
        ("escape", "back", "Back"),
    ]

    def __init__(self, payload: WorkflowPayload) -> None:
        super().__init__()
        self.payload = payload

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Container(classes="workflow-shell"):
            yield Static(self.payload.title, classes="screen-title")
            yield Static(self.payload.note, classes="screen-subtitle")
            with VerticalScroll(classes="dashboard-panel"):
                yield Static("Collected settings", classes="panel-title")
                for label, value in self.payload.summary:
                    with Horizontal(classes="summary-row"):
                        yield Label(label, classes="summary-label")
                        yield Static(value, classes="summary-value")
                yield Static("Equivalent command", classes="panel-title")
                yield Static(self.payload.command, classes="command-text")
                yield Static(
                    "The TUI only previews commands. Run the command from your shell.",
                    classes="status-note",
                )
            with Horizontal(classes="button-row"):
                yield Button("Back", id="back")
                yield Button("Done", id="done", variant="primary")
        yield Footer()

    def action_back(self) -> None:
        if len(self.app.screen_stack) > 1:
            self.app.pop_screen()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "done":
            event.stop()
            self.action_back()
            return
        if event.button.id == "back":
            event.stop()
            self.action_back()
