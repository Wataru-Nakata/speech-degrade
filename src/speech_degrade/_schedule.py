"""A stratified, random-access schedule. Drawing a scene never mutates global RNG state."""

from collections.abc import Iterable, Sequence
from functools import lru_cache
from hashlib import blake2b
from typing import TypeVar

import numpy as np

EFFECTS = ("room", "noise", "eq", "dynamics", "clip", "band", "codec", "loss")
CYCLE_SIZE = 512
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


@lru_cache(maxsize=32)
def _order(seed: int, epoch: int) -> tuple[int, ...]:
    return tuple(map(int, rng_for(seed, f"cycle/{epoch}").permutation(CYCLE_SIZE)))


def select(seed: int, index: int, effects: Iterable[str] | None) -> tuple[str, list[str]]:
    if effects is not None:
        requested = list(effects)
        if len(requested) != len(set(requested)) or any(name not in EFFECTS for name in requested):
            raise ValueError(f"Specify each effect at most once from {EFFECTS}")
        return "custom", [effect for effect in EFFECTS if effect in requested]

    epoch, offset = divmod(index, CYCLE_SIZE)
    slot = _order(seed, epoch)[offset]
    if slot < 256:
        return "factorial", [name for bit, name in enumerate(EFFECTS) if slot & (1 << bit)]
    if slot < 280:
        return "control", []
    if slot < 336:
        return "control", [EFFECTS[slot % len(EFFECTS)]]

    rng = rng_for(seed, f"scene/{index}")
    if slot < 416:
        scene, active = "indoor", {"room", "noise"}
        if rng.random() < 0.35:
            active.add("codec")
    elif slot < 464:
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
