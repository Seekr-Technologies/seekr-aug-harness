from __future__ import annotations

from types import SimpleNamespace

import pytest
from textual.widgets import Button, Checkbox, Input, Static

from sf_aug_harness.tui.app import SFAugApp
from sf_aug_harness.tui.screens.main_menu import MainMenuScreen
from sf_aug_harness.tui.screens.workflows import (
    FineTuneMonitorScreen,
    ModeOneGroundTruthPairsScreen,
    ContestationsScreen,
)
from sf_aug_harness.tui.widgets.command_preview import CommandPreview
from sf_aug_harness.tui.widgets.ft_metrics import FineTuneMetricsView
from sf_aug_harness.tui.widgets.path_input import PathInput, PathPickerScreen, PathSuggestionList
from sf_aug_harness.tui.widgets.stage_progress import StageProgress


@pytest.mark.asyncio
async def test_app_boots_with_main_menu() -> None:
    async with SFAugApp().run_test() as pilot:
        assert pilot.app.screen is not None


@pytest.mark.asyncio
async def test_mode_one_screen_builds_expected_command() -> None:
    async with SFAugApp().run_test() as pilot:
        await pilot.press("enter")
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, ModeOneGroundTruthPairsScreen)
        screen.query_one("#base-input", Input).value = "examples/base_sample.jsonl"
        screen.query_one("#ground-truth-pairs", Input).value = "examples/ground_truth_sample.json"
        screen.query_one("#output", Input).value = "/tmp/augmented.jsonl"
        screen.refresh_command_preview()

        command = screen.query_one("#command-preview", CommandPreview)._command
        assert "--base-input examples/base_sample.jsonl" in command
        assert "--ground-truth-pairs examples/ground_truth_sample.json" in command
        assert "--output /tmp/augmented.jsonl" in command


@pytest.mark.asyncio
async def test_mode_two_screen_builds_expected_command() -> None:
    async with SFAugApp().run_test() as pilot:
        await pilot.press("down", "enter")
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, ContestationsScreen)
        screen.query_one("#base-input", Input).value = "examples/base_sample.jsonl"
        screen.query_one("#contestations", Input).value = "examples/contestations_sample.jsonl"
        screen.query_one("#agent-id", Input).value = "agent-123"
        screen.query_one("#output", Input).value = "/tmp/augmented.jsonl"
        screen.refresh_command_preview()

        command = screen.query_one("#command-preview", CommandPreview)._command
        assert "--contestations examples/contestations_sample.jsonl" in command
        assert "--agent-id agent-123" in command
        assert "--judge-model Qwen/Qwen2.5-72B-Instruct" in command


@pytest.mark.asyncio
async def test_command_preview_is_opt_in_by_default() -> None:
    async with SFAugApp().run_test() as pilot:
        await pilot.press("enter")
        await pilot.pause()

        assert not pilot.app.screen.query_one("#show-command", Checkbox).value


@pytest.mark.asyncio
async def test_mode_two_back_returns_to_main_menu() -> None:
    async with SFAugApp().run_test() as pilot:
        await pilot.press("down", "enter")
        await pilot.pause()
        assert isinstance(pilot.app.screen, ContestationsScreen)

        await pilot.click(pilot.app.screen.query_one("#back", Button))
        await pilot.pause()

        assert isinstance(pilot.app.screen, MainMenuScreen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("menu_down_presses", "screen_type"),
    [
        (0, ModeOneGroundTruthPairsScreen),
        (1, ContestationsScreen),
        (2, FineTuneMonitorScreen),
    ],
)
async def test_workflow_back_returns_to_main_menu(menu_down_presses: int, screen_type: type) -> None:
    async with SFAugApp().run_test() as pilot:
        for _ in range(menu_down_presses):
            await pilot.press("down")
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(pilot.app.screen, screen_type)

        await pilot.click(pilot.app.screen.query_one("#back", Button))
        await pilot.pause()

        assert isinstance(pilot.app.screen, MainMenuScreen)


@pytest.mark.asyncio
async def test_path_input_opens_picker() -> None:
    async with SFAugApp().run_test() as pilot:
        await pilot.press("enter")
        await pilot.pause()
        screen = pilot.app.screen
        path_input = screen.query_one("#base-input", PathInput)
        await pilot.click(path_input)
        await pilot.pause()
        assert isinstance(pilot.app.screen, PathPickerScreen)


@pytest.mark.asyncio
async def test_path_input_at_opens_inline_fuzzy_suggestions() -> None:
    async with SFAugApp().run_test() as pilot:
        await pilot.press("enter")
        await pilot.pause()
        screen = pilot.app.screen
        path_input = screen.query_one("#base-input", PathInput)
        path_input.focus()

        await pilot.press("@")
        await pilot.pause()

        suggestions = screen.query_one(".path-suggestions", PathSuggestionList)
        assert suggestions.option_count > 0


@pytest.mark.asyncio
async def test_fine_tune_monitor_fetches_metrics(monkeypatch) -> None:
    async with SFAugApp().run_test() as pilot:
        for _ in range(2):
            await pilot.press("down")
        await pilot.press("enter")
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, FineTuneMonitorScreen)
        assert len(list(screen.query("#review-command"))) == 0
        screen.query_one("#ft-ids", Input).value = "ft-123"
        monkeypatch.setenv("SEEKR_API_KEY", "test-key")

        import seekrai
        import sf_aug_harness.engine.monitor as monitor

        monkeypatch.setattr(seekrai, "SeekrFlow", lambda api_key: object())
        monkeypatch.setattr(
            monitor,
            "get_job_metrics",
            lambda job_id, client: SimpleNamespace(
                job_status=SimpleNamespace(
                    job_id=job_id,
                    status="completed",
                    n_events=3,
                    latest_step=2,
                    latest_loss=0.7,
                    latest_validation_loss=None,
                    latest_accuracy=0.8,
                    tuned_model=None,
                ),
                loss_points=[(0, 1.2), (2, 0.7)],
                validation_loss_points=[],
                accuracy_points=[(1, 0.5), (2, 0.8)],
            ),
        )

        await screen.monitor_once()

        metrics = screen.query_one("#fine-tune-metrics", FineTuneMetricsView)
        summary = screen.query_one("#ft-metrics-summary", Static)
        assert "ft-123" in str(summary.content)
        assert "Training Loss" in str(summary.content)
        assert "Accuracy" in str(summary.content)
        assert "Validation Loss" not in str(summary.content)


@pytest.mark.asyncio
async def test_mode_two_agent_check_success(monkeypatch) -> None:
    async with SFAugApp().run_test() as pilot:
        await pilot.press("down", "enter")
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, ContestationsScreen)
        screen.query_one("#agent-id", Input).value = "agent-123"
        monkeypatch.setenv("SEEKR_API_KEY", "test-key")

        import seekrai
        import sf_aug_harness.engine.contestations as contestations

        monkeypatch.setattr(seekrai, "SeekrFlow", lambda api_key: object())
        monkeypatch.setattr(
            contestations,
            "validate_drafter_agent",
            lambda client, agent_id: SimpleNamespace(
                file_search_index="index-1",
                drafter_top_k=5,
                score_threshold=0.0,
            ),
        )

        screen.check_agent()
        status = screen.query_one("#agent-check-status", Static).content
        assert "FileSearch verified" in str(status)


def test_stage_progress_updates_renderable() -> None:
    progress = StageProgress(["Setting up", "Drafting"])
    progress.start("Setting up", message="creating judge")
    progress.complete("Setting up")
    progress.start("Drafting", counter="1/2")
    assert progress.stages["Setting up"].state == "done"
    assert progress.stages["Drafting"].state == "running"
