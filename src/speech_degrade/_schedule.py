"""Stateless sampling of independent effects or contextual scenes."""

from collections.abc import Iterable, Sequence
from hashlib import blake2b
from typing import TypeVar

import numpy as np

EFFECTS = ("room", "noise", "eq", "dynamics", "clip", "band", "codec", "loss")
DEFAULT_COUNT = 512
DEFAULT_SCENE_PROBABILITY = 0.2
T = TypeVar("T")


def check_id(number: int, name: str) -> int:
    if (
        isinstance(number, bool)
        or not isinstance(number, (int, np.integer))
        or not 0 <= int(number) < 2**64
    ):
        raise ValueError(f"{name} must be an unsigned 64-bit integer")
    return int(number)


def derive(seed: int, label: str) -> int:
    raw = blake2b(f"{seed}/{label}".encode(), digest_size=8).digest()
    return int.from_bytes(raw, "little")


def rng_for(seed: int, label: str) -> np.random.Generator:
    return np.random.default_rng(derive(seed, label))


def pick(rng: np.random.Generator, choices: Sequence[T]) -> T:
    return choices[int(rng.integers(len(choices)))]


def select(
    seed: int, index: int, effects: Iterable[str] | None, *, scene_probability: float
) -> tuple[str, list[str]]:
    if effects is not None:
        requested = list(effects)
        if len(requested) != len(set(requested)) or any(name not in EFFECTS for name in requested):
            raise ValueError(f"Specify each effect at most once from {EFFECTS}")
        return "custom", [effect for effect in EFFECTS if effect in requested]

    rng = rng_for(seed, f"policy/{index}")
    if rng.random() >= scene_probability:
        # A uniform mask gives independent 50% decisions in signal order.
        mask = int(rng.integers(1 << len(EFFECTS)))
        return "independent", [name for bit, name in enumerate(EFFECTS) if mask & (1 << bit)]

    slot = rng.integers(11)
    if slot < 5:
        scene, active = "indoor", {"room", "noise"}
        if rng.random() < 0.35:
            active.add("codec")
    elif slot < 8:
        scene, active = "call", {"room", "noise", "codec"}
        if rng.random() < 0.65:
            active.add("loss")
        if rng.random() < 0.7:
            active.add("band")
    else:
        scene, active = "street", {"noise"}
        if rng.random() < 0.5:
            active.add("codec")
        if rng.random() < 0.25:
            active.add("loss")
    # Clip less often than mic coloration or level control in the contextual scenes.
    count = int(rng.integers(1, 4))
    active.update(
        rng.choice(("eq", "dynamics", "clip", "band"), count, replace=False, p=(0.38, 0.32, 0.1, 0.2))
    )
    return scene, [effect for effect in EFFECTS if effect in active]
