"""Shared-room shoebox reflections and a frequency-dependent diffuse field."""

from functools import lru_cache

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


def draw(
    rng: np.random.Generator,
    sources: int,
    profiles: tuple[str, ...],
) -> dict:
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


@lru_cache(maxsize=16)
def _filters(rate: int) -> tuple[np.ndarray, np.ndarray]:
    return tuple(signal.firwin(81, f, fs=rate) for f in (500, 3000))


def _align(h: np.ndarray, arrival: float, half: int) -> np.ndarray:
    """Advance a measured-in-samples delay, including its fractional part."""
    origin = round(arrival)
    if not 0 <= origin < len(h):
        raise ValueError("Direct arrival outside the computed response")
    # Centered windowed sinc evaluates h at t + (arrival - origin).
    kernel = np.sinc(np.arange(-half, half + 1) + (arrival - origin)) * np.hanning(2 * half + 1)
    return signal.convolve(h, kernel / kernel.sum(), mode="same", method="direct")[origin:]


def _pra_early(room: dict, source: int, rate: int, transition: float) -> tuple[np.ndarray, dict]:
    import pyroomacoustics as pra

    size, mic = np.array(room["size_m"]), np.array(room["mic"])
    position = np.array(room["sources"][source])
    distance = float(np.linalg.norm(position - mic))
    volume = np.prod(size)
    area = 2 * (volume / size).sum()
    exponent = 0.161 * volume / (area * np.asarray(room["rt60_s"]))
    names = ("west", "east", "south", "north", "floor", "ceiling")
    materials = {
        name: pra.Material(
            {
                "center_freqs": [250, 1000, 4000],
                "coeffs": (-np.expm1(-exponent * weight)).tolist(),
            }
        )
        for name, weight in zip(names, room["walls"], strict=True)
    }
    box = pra.ShoeBox(size, fs=rate, materials=materials, max_order=7, use_rand_ism=False)
    box.set_sound_speed(_SPEED)
    box.add_microphone(mic)
    box.add_source(position)
    box.compute_rir()

    # Neither the largest reflection nor an arbitrary threshold defines time zero.
    half = int(pra.constants.get("frac_delay_length")) // 2
    propagation = distance * rate / box.c
    h = _align(np.asarray(box.rir[0][0], dtype=np.float64), propagation + half, half)
    h = h[: int(np.ceil(2 * transition * rate))]
    relative_time = np.arange(len(h)) / rate
    h *= distance * np.cos(0.5 * np.pi * np.clip(relative_time / transition - 1, 0, 1))
    return h, dict(
        version=pra.__version__, propagation_samples=float(propagation), filter_delay_samples=half
    )


def _response(room: dict, source: int, rate: int, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    size, mic = np.asarray(room["size_m"]), np.asarray(room["mic"])
    position = np.array(room["sources"][source])
    rt = np.array(room["rt60_s"])
    volume = np.prod(size)
    area = 2 * (volume / size).sum()
    direct = np.linalg.norm(position - mic)
    transition = np.clip(3 * (4 * volume / area) / _SPEED, 0.010, 0.062)
    n = int(np.ceil(rate * rt.max() * 1.1))
    early, info = _pra_early(room, source, rate, transition)
    info["source"] = source
    time = np.arange(n) / rate
    # Expected image density in a spherical shell, relative to the direct path.
    diffuse = rng.standard_normal(n) * direct * np.sqrt(4 * np.pi * _SPEED / (volume * rate))
    diffuse *= np.sin(0.5 * np.pi * np.clip(time / transition - 1, 0, 1))
    low, mid, high = (
        diffuse * np.exp(-np.log(1000) * (time + direct / _SPEED) / seconds) for seconds in rt
    )
    lo, hi = _filters(rate)
    response = high + signal.fftconvolve(low - mid, lo, mode="same")
    response += signal.fftconvolve(mid - high, hi, mode="same")
    response[: len(early)] += early
    response[0] = 1.0
    return response, info


def impulse(room: dict, source: int, rate: int, seed: int, library: Library) -> tuple[np.ndarray, dict]:
    if room["kind"] == "synthetic":
        h, info = _response(room, source, rate, rng_for(seed, f"diffuse/{source}"))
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
