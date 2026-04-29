from __future__ import annotations

import sys


def _run_legacy_module_main(module_name: str, argv: list[str]) -> None:
    original_argv = sys.argv[:]
    sys.argv = [f"sf-aug-harness {argv[0]}", *argv[1:]]
    try:
        if module_name == "prepare":
            from sf_aug_harness.engine.prepare import main as module_main
        elif module_name == "finetune":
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
        from sf_aug_harness.tui.app import run

        run()
        return

    if argv in (["-h"], ["--help"]):
        print(
            "SeekrFlow Augmentation Harness\n\n"
            "Usage:\n"
            "  sf-aug-harness                         Launch the TUI\n"
            "  sf-aug-harness [augment flags]         Run ground-truth or contestations augmentation\n"
            "  sf-aug-harness prepare [args]          Clean, dedupe, and rewrite a dataset\n"
            "  sf-aug-harness finetune [args]         Launch a fine-tuning job\n"
            "  sf-aug-harness monitor [args]          Monitor fine-tuning metrics\n\n"
            "Augmentation flags:\n"
        )

    if argv[0] in {"prepare", "finetune", "monitor"}:
        _run_legacy_module_main(argv[0], argv)
        return

    from sf_aug_harness.engine.augment import dispatch_args, parse_args

    args = parse_args(argv)
    raise SystemExit(dispatch_args(args, argv=argv))
