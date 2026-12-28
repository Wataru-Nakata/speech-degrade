"""Shared-room shoebox reflections and a frequency-dependent diffuse field."""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy import signal

from ._audio import read_asset, rms
from ._schedule import pick, rng_for
from .library import Library

# Minimum and maximum dimensions in metres, then nominal mid-band RT60 in seconds.
_PROFILES = {
    "booth": ((1.6, 1.5, 2.1), (2.7, 2.4, 2.7), (0.11, 0.25)),
    "bedroom": ((2.8, 2.5, 2.3), (5.5, 4.5, 3.1), (0.18, 0.48)),
    "tiled": ((1.9, 1.6, 2.2), (4.2, 3.5, 3.2), (0.55, 1.35)),
    "office": ((3.2, 3.0, 2.3), (7.5, 6.5, 3.5), (0.25, 0.7)),
    "meeting": ((5.0, 4.0, 2.6), (11.0, 8.0, 4.2), (0.32, 0.95)),
    "corridor": ((8.0, 1.6, 2.4), (22.0, 3.2, 3.6), (0.52, 1.5)),
    "classroom": ((6.0, 5.0, 2.8), (13.0, 10.0, 4.5), (0.45, 1.25)),
    "hall": ((12.0, 9.0, 4.0), (25.0, 18.0, 8.0), (0.85, 2.2)),
}
ROOM_TYPES = tuple(_PROFILES)
_SPEED = 343.0


def draw(rng: np.random.Generator, sources: int, profiles: tuple[str, ...]) -> dict:
    profile = pick(rng, profiles)
    small, large, bounds = _PROFILES[profile]
    size = rng.uniform(small, large)
    mid = np.exp(rng.uniform(*np.log(bounds)))
    times = [mid * rng.uniform(1.0, 1.28), mid, mid * rng.uniform(0.48, 0.88)]
    # Eyring mean loss is distributed over the six surfaces by area.
    face_area = np.repeat(np.prod(size) / size, 2)
    weights = rng.uniform(0.55, 1.45, 6)
    weights /= np.average(weights, weights=face_area)
    points = []
    for i in range(sources + 1):
        for _ in range(256):
            p = rng.uniform([0.2, 0.2, 0.6], [size[0] - 0.2, size[1] - 0.2, min(size[2] - 0.2, 2.0)])
            # Include close microphones even in large spaces.
            if i == 1 and rng.random() < 0.5:
                p = points[0] + rng.normal(0, 0.48, 3)
                if np.any(p < [0.15, 0.15, 0.45]) or np.any(p > size - 0.15):
                    continue
            if all(np.linalg.norm(p - other) >= 0.32 for other in points):
                points.append(p)
                break
        else:
            raise RuntimeError("Unable to fit the requested sources in the room")
    return dict(
        kind="synthetic",
        profile=profile,
        size_m=size.tolist(),
        rt60_s=list(map(float, times)),
        walls=weights.tolist(),
        mic=points[0].tolist(),
        sources=[p.tolist() for p in points[1:]],
    )


@lru_cache(maxsize=1)
def _images() -> tuple[np.ndarray, np.ndarray]:
    cells = np.array([p for p in product(range(-7, 8), repeat=3) if 0 < sum(map(abs, p)) <= 7])
    near = (np.abs(cells) + (cells < 0)) // 2
    hits = np.stack((near, np.abs(cells) - near), axis=-1).reshape(-1, 6)
    return cells, hits


@lru_cache(maxsize=16)
def _filters(rate: int) -> tuple[np.ndarray, np.ndarray]:
    return tuple(signal.firwin(81, f, fs=rate) for f in (500, 3000))


def _response(room: dict, source: int, rate: int, rng: np.random.Generator) -> np.ndarray:
    size, mic = np.asarray(room["size_m"]), np.asarray(room["mic"])
    position = np.array(room["sources"][source])
    rt = np.array(room["rt60_s"])
    volume = np.prod(size)
    area = 2 * (volume / size).sum()
    direct = np.linalg.norm(position - mic)

    cells, hits = _images()
    images = cells * size + np.where(cells % 2, size - position, position)
    distance = np.linalg.norm(images - mic, axis=1)
    arrival = np.maximum((distance - direct) / _SPEED, 0.0)
    transition = np.clip(3 * (4 * volume / area) / _SPEED, 0.010, 0.062)
    keep = arrival < transition * 2
    distance, arrival = distance[keep], arrival[keep]
    bounces = hits[keep] @ room["walls"]
    delay = arrival * rate
    left = delay.astype(int)
    frac = delay - left
    early = (direct / distance) * np.cos(0.5 * np.pi * np.clip(arrival / transition - 1, 0, 1))

    n = int(np.ceil(rate * rt.max() * 1.1))
    time = np.arange(n) / rate
    # Expected image density in a spherical shell, relative to the direct path.
    diffuse = rng.standard_normal(n) * direct * np.sqrt(4 * np.pi * _SPEED / (volume * rate))
    diffuse *= np.sin(0.5 * np.pi * np.clip(time / transition - 1, 0, 1))
    bands = []
    for seconds in rt:
        gain = early * np.exp(-0.5 * 0.161 * volume / (area * seconds) * bounces)
        wave = np.bincount(left, gain * (1 - frac), minlength=n)[:n]
        wave += np.bincount(left + 1, gain * frac, minlength=n)[:n]
        wave += diffuse * np.exp(-np.log(1000) * (time + direct / _SPEED) / seconds)
        bands.append(wave)
    low, mid, high = bands
    lo, hi = _filters(rate)
    response = high + signal.fftconvolve(low - mid, lo, mode="same")
    response += signal.fftconvolve(mid - high, hi, mode="same")
    response[0] = 1.0
    return response


def impulse(room: dict, source: int, rate: int, seed: int, library: Library) -> tuple[np.ndarray, dict]:
    if room["kind"] == "synthetic":
        h = _response(room, source, rate, rng_for(seed, f"diffuse/{source}"))
        info = {"source": source}
    else:
        key = room["paths"][source]
        h, info = read_asset(library, key, rate)
        info["id"] = key
    if not np.isfinite(h).all() or np.max(np.abs(h)) < 1e-10:
        raise ValueError("RIR has no usable energy")
    return h, info


def convolve(x: np.ndarray, response: np.ndarray) -> np.ndarray:
    y = signal.fftconvolve(x, response)[: len(x)]
    return y * (rms(x) / max(1e-12, rms(y)))
