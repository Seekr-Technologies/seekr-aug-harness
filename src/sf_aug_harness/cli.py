from __future__ import annotations

import sys


def _print_command_overview(*, include_no_args_notice: bool = False, file=None) -> None:
    file = sys.stdout if file is None else file
    if include_no_args_notice:
        print("Use one of the CLI commands below.\n", file=file)

    overview = (
        "SeekrFlow Augmentation Harness\n\n"
        "Usage:\n"
        "  sf-aug-harness                         Show this help\n"
        "  sf-aug-harness --version               Show package version\n"
        "  sf-aug-harness profile [args]          Profile an alignment dataset into pipeline state\n"
        "  sf-aug-harness flag [args]             Flag row-level quality issues into pipeline state\n"
        "  sf-aug-harness repair [args]           Record repair/filter decisions in pipeline state\n"
        "  sf-aug-harness mixin [args]            Add external behavior examples to pipeline state\n"
        "  sf-aug-harness augment [mode] [args]   Add generated examples to pipeline state\n"
        "  sf-aug-harness export [args]           Materialize final train JSONL from pipeline state\n"
        "  sf-aug-harness finetune [args]         Launch a fine-tuning job\n"
        "  sf-aug-harness monitor [args]          Monitor fine-tuning metrics\n"
    )
    print(overview, file=file)


def _print_version(file=None) -> None:
    from sf_aug_harness import __version__

    file = sys.stdout if file is None else file
    print(f"sf-aug-harness {__version__}", file=file)


def _run_module_main(module_name: str, argv: list[str]) -> None:
    original_argv = sys.argv[:]
    sys.argv = [f"sf-aug-harness {argv[0]}", *argv[1:]]
    try:
        if module_name == "finetune":
            from sf_aug_harness.engine.finetune import main as module_main
        elif module_name == "monitor":
            from sf_aug_harness.engine.monitor import main as module_main
        else:
            raise SystemExit(f"unknown subcommand: {argv[0]}")
        raise SystemExit(module_main())
    finally:
        sys.argv = original_argv


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)

    if not argv:
        _print_command_overview(include_no_args_notice=True)
        return

    if argv in (["-h"], ["--help"]):
        _print_command_overview()
        return

    if argv == ["--version"]:
        _print_version()
        return

    if argv[0] == "profile":
        from sf_aug_harness.profile import main as profile_main

        raise SystemExit(profile_main(argv[1:]))

    if argv[0] == "flag":
        from sf_aug_harness.flag import main as flag_main

        raise SystemExit(flag_main(argv[1:]))

    if argv[0] == "repair":
        from sf_aug_harness.repair import main as repair_main

        raise SystemExit(repair_main(argv[1:]))

    if argv[0] == "mixin":
        from sf_aug_harness.mixin import main as mixin_main

        raise SystemExit(mixin_main(argv[1:]))

    if argv[0] == "augment":
        from sf_aug_harness.augment import main as augment_main

        raise SystemExit(augment_main(argv[1:]))

    if argv[0] == "export":
        from sf_aug_harness.export import main as export_main

        raise SystemExit(export_main(argv[1:]))

    if argv[0] in {"finetune", "monitor"}:
        _run_module_main(argv[0], argv)
        return

    print(f"unknown subcommand: {argv[0]}", file=sys.stderr)
    _print_command_overview(file=sys.stderr)
    raise SystemExit(2)
