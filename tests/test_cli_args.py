from __future__ import annotations

import pytest

from sf_aug_harness import __version__, cli


def test_no_args_prints_supported_help(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main([])

    captured = capsys.readouterr()
    assert "SeekrFlow Augmentation Harness" in captured.out
    assert "sf-aug-harness profile [args]" in captured.out
    assert "sf-aug-harness augment [mode] [args]" in captured.out
    assert "sf-aug-harness prepare [args]" not in captured.out
    assert "sf-aug-harness [augment flags]" not in captured.out


def test_top_level_help_returns_without_legacy_augment_parser(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["--help"])

    captured = capsys.readouterr()
    assert "Augmentation flags:" not in captured.out
    assert "--base-input" not in captured.out


def test_top_level_version_prints_package_version(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.main(["--version"])

    captured = capsys.readouterr()
    assert captured.out == f"sf-aug-harness {__version__}\n"


@pytest.mark.parametrize("argv", [["prepare"], ["--base-input", "base.jsonl"]])
def test_removed_direct_data_commands_fail(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(argv)

    assert excinfo.value.code == 2
