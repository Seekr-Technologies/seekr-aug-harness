from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static


BANNER = r"""
  ____  _____        _    _   _  ____
 / ___||  ___|      / \  | | | |/ ___|
 \___ \| |_  _____ / _ \ | | | | |  _
  ___) |  _|______/ ___ \| |_| | |_| |
 |____/|_|       /_/   \_\\___/ \____|
"""


class Banner(Static):
    """Client-facing product banner for the TUI shell."""

    DEFAULT_CSS = """
    Banner {
        height: auto;
        margin-bottom: 1;
        padding: 1 2;
        border: tall $accent;
        content-align: center middle;
    }
    """

    def compose(self) -> ComposeResult:
        yield Static(BANNER, id="banner-logo")
        yield Static("SeekrFlow Augmentation Harness", id="banner-title")
        yield Static("Augment datasets and monitor fine-tune jobs. v0.1.0", id="banner-subtitle")
