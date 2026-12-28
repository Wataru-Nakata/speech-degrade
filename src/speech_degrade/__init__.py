"""Single-speaker speech augmentation."""

from ._channel import CODECS
from ._schedule import CYCLE_SIZE, EFFECTS
from .library import Library
from .noise import NOISE_TYPES
from .pipeline import Augmenter, Result, degrade
from .rooms import ROOM_TYPES

__all__ = [
    "CODECS",
    "CYCLE_SIZE",
    "EFFECTS",
    "NOISE_TYPES",
    "ROOM_TYPES",
    "Augmenter",
    "Library",
    "Result",
    "degrade",
]
