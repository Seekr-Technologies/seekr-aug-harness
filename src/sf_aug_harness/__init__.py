"""Client-facing SeekrFlow augmentation harness package."""

from importlib.metadata import PackageNotFoundError, version

from sf_aug_harness.cli import main

try:
    __version__ = version("sf-aug-harness")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = ["__version__", "main"]
