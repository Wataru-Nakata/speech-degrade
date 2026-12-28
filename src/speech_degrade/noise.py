"""Procedural, non-vocal sources. No recordings or learned weights are required."""

import numpy as np
from scipy import signal

from ._audio import activity, read_asset, rms
from ._schedule import pick, rng_for
from .library import Library

_INDOOR = ("fan", "ventilation", "hum", "vacuum", "keyboard", "cutlery", "footsteps", "hammer")
_OUTDOOR = ("wind", "rain", "traffic", "engine", "drill", "insects")
NOISE_TYPES = _INDOOR + _OUTDOOR + ("white", "pink", "static")


def draw(
    rng: np.random.Generator,
    scene: str,
    library: Library,
    recorded: float,
    families: tuple[str, ...],
    max_sources: int,
    snr_db: tuple[float, float],
) -> dict:
    if scene in ("indoor", "call"):
        context = _INDOOR
    elif scene == "street":
        context = _OUTDOOR + ("footsteps", "hammer")
    else:
        context = NOISE_TYPES
    options = [name for name in families if name in context] or list(families)
    target = float(rng.uniform(*snr_db))
    layers, used = [], set()
    count = min(max_sources, pick(rng, (1, 1, 1, 1, 2, 2, 2, 3)))
    for i in range(count):
        layer = library._draw_noise(rng, used, scene) if rng.random() < recorded else None
        if layer is None:
            if not options or recorded == 1:
                break
            name = options.pop(int(rng.integers(len(options))))
            layer = dict(kind="synthetic", category=name, dry=name not in ("white", "pink", "static"))
        layer["relative_db"] = 0.0 if i == 0 else float(rng.uniform(-12, -2))
        layers.append(layer)
    if not layers:
        raise ValueError("No eligible noise sources")
    return dict(snr_db=target, layers=layers)


def _envelope(rng: np.random.Generator, n: int, rate: int, frequency: float) -> np.ndarray:
    grid = np.linspace(0, n, max(3, round(frequency * n / rate) + 2))
    return np.interp(np.arange(n), grid, rng.random(len(grid)))


def _band(x: np.ndarray, rate: int, low: float, high: float) -> np.ndarray:
    coeffs = signal.butter(2, (low, min(0.477 * rate, high)), fs=rate, btype="bandpass", output="sos")
    y = signal.sosfilt(coeffs, x)
    return y / max(rms(y), 1e-12)


def _impacts(name: str, rng: np.random.Generator, n: int, rate: int) -> np.ndarray:
    # Impact spectra, duration and event density differ between source types.
    lo, hi, decay, density = {
        "keyboard": (550, 5500, 0.009, 7.5),
        "cutlery": (1100, 8500, 0.072, 2.5),
        "footsteps": (40, 290, 0.043, 1.8),
        "hammer": (75, 3100, 0.035, 2.2),
    }[name]
    y = np.zeros(n)
    period = rate / (density * rng.uniform(0.7, 1.45))
    start = int(rng.uniform(0, min(0.65 * n, period)))
    while start < n:
        tau = decay * rng.uniform(0.65, 1.6)
        duration = min(n - start, int(6 * tau * rate))
        t = np.arange(duration) / rate
        hit = _band(rng.standard_normal(duration), rate, lo, hi)
        if name in ("cutlery", "hammer"):
            f = rng.uniform(lo, min(hi, rate * 0.44))
            hit = 0.45 * hit + np.cos(2 * np.pi * f * t)
        pulse = np.exp(-t / tau) * hit * rng.uniform(0.3, 1.0)
        y[start : start + duration] += pulse
        if name == "keyboard":
            release = start + int(rate * rng.uniform(0.03, 0.09))
            if release < n:
                size = min(duration, n - release)
                y[release : release + size] += 0.45 * pulse[:size]
        if name in ("keyboard", "cutlery"):
            interval = rng.exponential(period) + 0.015 * rate
        else:
            interval = period * rng.uniform(0.8, 1.2)
        start += max(1, int(interval))
    return y


def _synthesize(name: str, rng: np.random.Generator, length: int, rate: int) -> np.ndarray:
    n = max(rate // 4, length)
    white = rng.standard_normal(n)
    slow = _envelope(rng, n, rate, rng.uniform(0.7, 3))
    if name == "white":
        y = white
    elif name == "pink":
        freq = np.fft.rfftfreq(n, d=1 / rate)
        y = np.fft.irfft(np.fft.rfft(white) / np.sqrt(np.maximum(freq, 25)), n)
    elif name in ("keyboard", "cutlery", "footsteps", "hammer"):
        y = _impacts(name, rng, n, rate)
    elif name == "wind":
        gusts = (0.04 + slow**3) * (0.25 + _envelope(rng, n, rate, 12))
        y = gusts * (
            _band(white, rate, 25, rng.uniform(100, 350)) + 0.12 * _band(white, rate, 450, 2500)
        )
    elif name == "rain":
        drops = white * (rng.random(n) < rng.uniform(100, 650) / rate)
        y = (0.4 + slow) * (_band(white, rate, 650, 7800) + 0.38 * _band(drops, rate, 1500, 6200))
    elif name == "static":
        clicks = rng.random(n) < rng.uniform(10, 120) / rate
        y = white * (0.06 + 0.14 * slow + 3 * clicks)
    elif name == "ventilation":
        y = (0.7 + slow) * _band(white, rate, rng.uniform(45, 120), rng.uniform(450, 1400))
    else:
        f, bandwidth = {
            "hum": (pick(rng, (50.0, 60.0)), 0.001),
            "fan": (rng.uniform(45, 140), 0.025),
            "vacuum": (rng.uniform(340, 720), 0.06),
            "engine": (rng.uniform(48, 110), 0.85),
            "traffic": (rng.uniform(50, 95), 0.18),
            "drill": (rng.uniform(360, 890), 0.22),
            "insects": (rng.uniform(2150, min(4900, rate * 0.40)), 0.015),
        }[name]
        t = np.arange(n) / rate
        level = 0.35 + 0.65 * slow
        if name == "traffic":
            crossing = (t - rng.uniform(0, n / rate)) / rng.uniform(0.18, 1.1)
            level = 0.08 + 1 / np.sqrt(1 + crossing**2)
            slow = 0.5 - np.arctan(crossing) / np.pi
        elif name in ("drill", "insects"):
            pulses = rng.uniform(1.5, 5) if name == "drill" else rng.uniform(12, 30)
            level *= 0.02 + (0.5 + 0.5 * np.sin(2 * np.pi * pulses * t)) ** 2
        phase = rng.uniform(0, 2 * np.pi) + 2 * np.pi * f / rate * np.cumsum(1 + bandwidth * slow)
        tone = np.sin(phase)
        for k in range(2, 9):
            if k * f * (1 + bandwidth) < rate * 0.47:
                tone += rng.uniform(0.4, 1.3) / k * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
        turbulence = {
            "fan": (45, 800, 0.95),
            "vacuum": (230, 5600, 1.3),
            "traffic": (120, 4000, 1.5),
            "engine": (45, 1150, 0.45),
            "drill": (850, 5200, 0.85),
            "hum": (55, 800, 0.03),
            "insects": (1870, 6500, 0.18),
        }[name]
        lo, hi, weight = turbulence
        y = level * (tone + weight * _band(white, rate, lo, hi))
    # Tiny test windows should still contain part of an event.
    start = max(0, min(int(np.argmax(np.abs(y))) - length // 2, n - length)) if length < n else 0
    return y[start : start + length]


def source(
    layer: dict, i: int, seed: int, n: int, rate: int, library: Library
) -> tuple[np.ndarray, dict]:
    rng = rng_for(seed, f"source/{i}")
    if layer["kind"] == "recorded":
        return read_asset(library, layer["id"], rate, length=n, rng=rng)
    return _synthesize(layer["category"], rng, n, rate), {}


def mix(x: np.ndarray, noise: np.ndarray, rate: int, target: float) -> tuple[np.ndarray, dict]:
    active = activity(x, rate)
    # A transient may only overlap a pause. Avoid an unbounded gain from a near-zero denominator.
    reference = rms(x[active])
    overlap = rms(noise[active])
    floor = 0.25 * rms(noise)
    if floor <= 1e-12:
        raise ValueError("No usable noise energy")
    gain = reference * 10 ** (-target / 20) / max(overlap, floor)
    actual = float(20 * np.log10(reference / (gain * overlap))) if gain * overlap > 0 else None
    return x + gain * noise, dict(active_snr_db=actual, gain_limited=overlap < floor)
