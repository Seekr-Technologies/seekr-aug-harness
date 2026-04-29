from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from textual import events
from textual.app import ComposeResult
from textual.containers import Container
from textual.screen import ModalScreen
from textual.widgets import Button, DirectoryTree, Input, OptionList, Static
from textual.widgets.option_list import Option


class PathPickerScreen(ModalScreen[str | None]):
    """Small modal file picker used by PathInput."""

    BINDINGS = [
        ("escape", "cancel", "Cancel"),
    ]

    def __init__(self, start_path: Path | None = None) -> None:
        super().__init__()
        self.start_path = start_path or Path.cwd()

    def compose(self) -> ComposeResult:
        with Container(id="path-picker"):
            yield Static("Select a file", classes="panel-title")
            yield DirectoryTree(str(self.start_path), id="path-tree")
            yield Button("Cancel", id="cancel")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self.dismiss(None)

    def on_directory_tree_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        self.dismiss(str(event.path))


SKIPPED_PATH_PARTS = {".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".venv", "__pycache__", "node_modules"}


@lru_cache(maxsize=8)
def _candidate_paths(root: str) -> tuple[str, ...]:
    """Return a bounded list of project-local paths for inline completion."""
    root_path = Path(root)
    candidates: list[str] = []
    for path in root_path.rglob("*"):
        try:
            relative = path.relative_to(root_path)
        except ValueError:
            continue
        if any(part in SKIPPED_PATH_PARTS for part in relative.parts):
            continue
        display = str(relative)
        if path.is_dir():
            display += "/"
        candidates.append(display)
        if len(candidates) >= 4000:
            break
    return tuple(sorted(candidates, key=str.lower))


def _fuzzy_score(query: str, candidate: str) -> float | None:
    """Score candidate by ordered-character match with path-boundary bonuses."""
    if not query:
        return 1.0

    query_lower = query.lower()
    candidate_lower = candidate.lower()
    positions: list[int] = []
    start = 0
    for char in query_lower:
        index = candidate_lower.find(char, start)
        if index == -1:
            return None
        positions.append(index)
        start = index + 1

    span = positions[-1] - positions[0] + 1
    boundary_bonus = sum(1 for pos in positions if pos == 0 or candidate[pos - 1] in {"/", "-", "_", "."})
    substring_bonus = 20 if query_lower in candidate_lower else 0
    basename = candidate_lower.rsplit("/", 1)[-1]
    basename_bonus = 10 if basename.startswith(query_lower) else 0
    compactness = max(0, 12 - span)
    return substring_bonus + basename_bonus + boundary_bonus * 4 + compactness - len(candidate) * 0.01


def _matches(query: str, *, root: Path | None = None, limit: int = 8) -> list[str]:
    root_path = root or Path.cwd()
    scored: list[tuple[float, str]] = []
    for candidate in _candidate_paths(str(root_path.resolve())):
        score = _fuzzy_score(query, candidate)
        if score is not None:
            scored.append((score, candidate))
    scored.sort(key=lambda item: (-item[0], item[1].lower()))
    return [candidate for _score, candidate in scored[:limit]]


class PathSuggestionList(OptionList):
    """Inline fuzzy suggestion list owned by a PathInput."""

    def __init__(self, owner: "PathInput") -> None:
        super().__init__(id=f"{owner.id or 'path'}-suggestions", classes="path-suggestions", compact=True)
        self.owner = owner

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.run_worker(self.owner.accept_suggestion())


class PathInput(Input):
    """Path input with click-to-browse and @ fuzzy inline completion."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._picker_open = False
        self._suggestions: PathSuggestionList | None = None

    async def on_click(self, event: events.Click) -> None:
        event.stop()
        await self.open_picker()

    async def on_key(self, event: events.Key) -> None:
        if self._suggestions is not None:
            if event.key == "down":
                event.prevent_default()
                event.stop()
                self._suggestions.action_cursor_down()
                return
            if event.key == "up":
                event.prevent_default()
                event.stop()
                self._suggestions.action_cursor_up()
                return
            if event.key in {"enter", "tab"}:
                event.prevent_default()
                event.stop()
                await self.accept_suggestion()
                return
            if event.key == "escape":
                event.prevent_default()
                event.stop()
                await self.close_suggestions()
                return

        if event.character == "@" and not self.value:
            event.prevent_default()
            event.stop()
            self.value = "@"
            self.cursor_position = len(self.value)
            await self.open_suggestions("")

    async def on_input_changed(self, event: Input.Changed) -> None:
        if event.input is not self:
            return
        if event.value.startswith("@"):
            await self.open_suggestions(event.value[1:])
            return
        await self.close_suggestions()

    async def open_picker(self) -> None:
        if self._picker_open:
            return
        self._picker_open = True

        def _set_path(result: str | None) -> None:
            self._picker_open = False
            if result:
                self.value = result

        self.app.push_screen(PathPickerScreen(), callback=_set_path)

    async def open_suggestions(self, query: str) -> None:
        if self._suggestions is None:
            self._suggestions = PathSuggestionList(self)
            await self.parent.mount(self._suggestions, after=self)
        options = [Option(path, id=path) for path in _matches(query)]
        if not options:
            options = [Option("No matching paths", id="", disabled=True)]
        self._suggestions.set_options(options)
        self._suggestions.highlighted = 0 if options and options[0].id else None

    async def close_suggestions(self) -> None:
        suggestions = self._suggestions
        self._suggestions = None
        if suggestions is not None:
            await suggestions.remove()

    async def accept_suggestion(self) -> None:
        suggestions = self._suggestions
        if suggestions is None or suggestions.highlighted is None:
            return
        option = suggestions.get_option_at_index(suggestions.highlighted)
        if option.id:
            self.value = str(option.id)
            self.cursor_position = len(self.value)
        await self.close_suggestions()
