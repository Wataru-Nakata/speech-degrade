"""Mono timebase and level conventions used across the pipeline."""

from math import gcd

import numpy as np
from scipy import signal

from .library import Library

RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000)


def waveform(audio: np.ndarray, rate: int) -> np.ndarray:
    if not isinstance(rate, (int, np.integer)) or rate not in RATES:
        raise ValueError(f"Supported sample rates in Hz: {RATES}")
    x = np.asarray(audio)
    if x.ndim != 1 or x.size == 0 or x.dtype.kind != "f":
        raise ValueError("Expected a nonempty mono floating-point waveform of shape [samples]")
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1.0:
        raise ValueError("Input samples must be finite and normalized to [-1, 1]")
    return x.astype(np.float64, copy=True)


def convert(x: np.ndarray, source: int, target: int, size: int | None = None) -> np.ndarray:
    if source != target:
        divisor = gcd(source, target)
        x = signal.resample_poly(x, target // divisor, source // divisor)
    if size is not None:
        if x.size < size:
            x = np.pad(x, (0, size - x.size))
        x = x[:size]
    return x


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def activity(x: np.ndarray, rate: int) -> np.ndarray:
    width = round(0.02 * rate)
    starts = np.arange(0, len(x), width)
    powers = np.add.reduceat(x * x, starts) / np.minimum(width, len(x) - starts)
    return np.repeat(powers >= powers.max() * 1e-4, width)[: len(x)]


def read_asset(
    library: Library,
    key: str,
    rate: int,
    *,
    length: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    """Read a bounded crop of noise, or the first five seconds of a measured RIR."""
    asset = library._files[key]
    with asset.open() as stream:
        source = stream.samplerate
        if asset.rate is not None and asset.rate != source:
            raise ValueError(f"Unexpected sample rate for {key}: got {source} Hz")
        if not 1000 <= source <= 384000 or not 1 <= stream.channels <= 32 or stream.frames <= 0:
            raise ValueError(f"Unusable audio header for {key}")
        if length is None and stream.channels != 1:
            raise ValueError("Use one channel per measured RIR file")
        count = 5 * source if length is None else (length * source + rate - 1) // rate
        last = max(0, stream.frames - count)
        for _ in range(4):
            start = int(rng.integers(last + 1)) if rng is not None and last else 0
            stream.seek(start)
            x = stream.read(count, dtype="float64", always_2d=True).mean(axis=1)
            if x.size and np.isfinite(x).all() and np.max(np.abs(x)) > 1e-10:
                break
        else:
            raise ValueError(f"Silent or invalid audio in {key}")

    info = dict(source_rate=source, start=start, frames=len(x))
    if length is None:
        onset = library._onsets.get(key, int(np.argmax(np.abs(x))))
        if onset >= x.size:
            raise ValueError(f"Direct arrival outside retained RIR for {key}")
        info["direct_sample"] = onset
        return convert(x[onset:], source, rate), info
    x = convert(x, source, rate)[:length]
    fade = min(round(rate * 0.003), len(x) // 4)
    if fade >= 2:
        ramp = np.linspace(0.01, 1, fade)
        x[:fade] *= ramp
        x[-fade:] *= ramp[::-1]
    # Place a short event once. Looping it would create an artificial periodic source.
    if rng is None:
        raise ValueError("Noise placement requires a random generator")
    position = int(rng.integers(length - x.size + 1))
    info["position"] = position
    return np.pad(x, (position, length - x.size - position)), info
