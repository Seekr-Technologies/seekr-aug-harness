from __future__ import annotations

from pathlib import Path

from textual.app import App
from textual.screen import Screen

from sf_aug_harness.tui.screens.main_menu import MainMenuScreen


class SFAugApp(App[None]):
    """Textual command builder for the SeekrFlow augmentation harness."""

    CSS_PATH = Path(__file__).with_name("app.tcss")
    TITLE = "SeekrFlow Augmentation Harness"
    SUB_TITLE = "Augment datasets and monitor fine-tunes"

    BINDINGS = [
        ("ctrl+q", "quit", "Quit"),
    ]

    def get_default_screen(self) -> Screen:
        return MainMenuScreen()


def run() -> None:
    SFAugApp().run()
