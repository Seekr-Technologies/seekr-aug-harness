from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Container
from textual.screen import Screen
from textual.widgets import Footer, Header, Label, ListItem, ListView, Static

from sf_aug_harness.tui.banner import Banner
from sf_aug_harness.tui.screens.workflows import (
    FineTuneMonitorScreen,
    ModeOneGroundTruthPairsScreen,
    ContestationsScreen,
)


class MainMenuScreen(Screen[None]):
    """Main menu for the augmentation TUI."""

    MENU_ITEMS = [
        ("ground-truth", "Augment using ground truth", ModeOneGroundTruthPairsScreen),
        ("contestations", "Augment using contestations", ContestationsScreen),
        ("monitor-finetune", "Monitor FT", FineTuneMonitorScreen),
        ("exit", "Exit", None),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Container(id="main-menu"):
            yield Banner()
            yield Static("What do you want to do?", id="menu-heading")
            yield ListView(
                *[
                    ListItem(Label(label), id=item_id)
                    for item_id, label, _screen_class in self.MENU_ITEMS
                ],
                id="menu-actions",
            )
            yield Static("Enter selects. Escape goes back. Ctrl+Q exits.", id="menu-help")
        yield Footer()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        item_id = event.item.id or ""
        if item_id == "exit":
            self.app.exit()
            return

        screens = {key: screen_class for key, _label, screen_class in self.MENU_ITEMS}
        screen_class = screens.get(item_id)
        if screen_class is not None:
            self.app.push_screen(screen_class())
