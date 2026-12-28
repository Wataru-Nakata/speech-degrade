"""Microphone coloration, gain control, overload and channel bandwidth."""

import numpy as np
from scipy import signal

from ._audio import convert, rms
from ._schedule import pick, rng_for


def draw(seed: int, effects: list[str], scene: str) -> dict:
    config = {}
    if "eq" in effects:
        rng = rng_for(seed, "eq")
        curve = rng.uniform(-9, 9, 6)
        if scene in ("call", "street"):
            curve[0] = rng.uniform(-22, -8)
        config["eq"] = dict(gains_db=curve.tolist())
    if "dynamics" in effects:
        rng = rng_for(seed, "dynamics")
        config["dynamics"] = dict(
            mode=pick(rng, ("agc", "compressor", "limiter")),
            ratio=float(rng.uniform(2, 8)),
            threshold_db=float(rng.uniform(-12, -3)),
            release_ms=float(rng.uniform(45, 300)),
        )
    if "clip" in effects:
        rng = rng_for(seed, "clip")
        config["clip"] = dict(
            mode=pick(rng, ("hard", "soft")), fraction=float(10 ** rng.uniform(-3, -1))
        )
    if "band" in effects:
        rng = rng_for(seed, "band")
        cutoff = rng.uniform(2300, 4100) if scene == "call" else rng.uniform(2400, 11000)
        config["band"] = dict(highpass_hz=float(rng.uniform(45, 250)), lowpass_hz=float(cutoff))
    return config


def _dynamics(
    x: np.ndarray, rate: int, mode: str, ratio: float, threshold_db: float, release_ms: float
) -> np.ndarray:
    # Work at 5 ms resolution so the envelope is cheap even on long clips.
    width = round(rate * 0.005)
    starts = np.arange(0, len(x), width)
    envelope = np.maximum.reduceat(np.abs(x), starts)
    peak = max(float(envelope.max()), 1e-12)
    levels = 20 * np.log10(np.maximum(envelope / peak, 1e-6))
    if mode == "agc":
        desired = np.clip(threshold_db - levels, -12, 15)
    else:
        slope = 1 if mode == "limiter" else 1 - 1 / ratio
        desired = -np.maximum(0.0, levels - threshold_db) * slope
    attack = np.exp(-5 / (1 if mode == "limiter" else 12))
    release = np.exp(-5 / release_ms)
    gain = desired[0]
    for i, target in enumerate(desired):
        alpha = attack if target < gain else release
        gain = alpha * gain + (1 - alpha) * target
        desired[i] = gain
    return x * 10 ** (np.interp(np.arange(len(x)), starts, desired) / 20)


def apply(x: np.ndarray, rate: int, config: dict) -> tuple[np.ndarray, dict]:
    report = {}
    if "eq" in config:
        knots = [0, 90, 330, 1100, 3000, rate / 2]
        gains = 10 ** (np.array(config["eq"]["gains_db"]) / 20)
        taps = signal.firwin2(257, knots, gains, fs=rate)
        x = signal.fftconvolve(x, taps, mode="same")
    if "dynamics" in config:
        x = _dynamics(x, rate, **config["dynamics"])
    if "clip" in config:
        rule = config["clip"]
        magnitudes = np.abs(x)
        nonzero = magnitudes[magnitudes > 1e-10]
        if nonzero.size:
            threshold = float(np.quantile(nonzero, 1 - rule["fraction"]))
            report["clip_threshold"] = threshold
            if rule["mode"] == "hard":
                x = np.clip(x, -threshold, threshold)
            else:
                x = threshold * np.tanh(x / threshold)
    if "band" in config:
        rule = config["band"]
        # Keep the intermediate rate below the input even at narrowband rates.
        inner = min(round(0.85 * rate), 2 * round(rule["lowpass_hz"]))
        inner = max(1000, 100 * round(inner / 100))
        highpass = signal.butter(2, rule["highpass_hz"], btype="highpass", fs=rate, output="sos")
        x = signal.sosfiltfilt(highpass, x, padlen=min(15, len(x) - 1))
        x = convert(convert(x, rate, inner), inner, rate, len(x))
        report["intermediate_rate"] = inner
    if not np.isfinite(rms(x)):
        raise FloatingPointError("Device processing produced invalid audio")
    return x, report
