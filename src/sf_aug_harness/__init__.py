"""Client-facing SeekrFlow augmentation harness package."""

from sf_aug_harness.cli import main
from sf_aug_harness.engine.augment import dispatch_args, parse_args

__version__ = "0.1.0"

__all__ = ["__version__", "dispatch_args", "main", "parse_args"]
