"""Portable companders, optional real codecs and bursty frame loss."""

import io
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from . import _opus
from ._audio import convert
from ._schedule import pick, rng_for

_WAV = {"mulaw": "ULAW", "alaw": "ALAW", "ima_adpcm": "IMA_ADPCM", "ms_adpcm": "MS_ADPCM"}
PORTABLE = tuple(_WAV)
CODECS = (*PORTABLE, "opus", "mp3", "aac")


def draw(seed: int, effects: list[str], codecs: tuple[str, ...]) -> dict:
    config = {}
    name = None
    if "codec" in effects:
        rng = rng_for(seed, "codec")
        name = pick(rng, codecs)
        if name in ("mulaw", "alaw"):
            kbps = 64
        elif name in ("ima_adpcm", "ms_adpcm"):
            kbps = pick(rng, (64, 96, 128))
        elif name == "aac":
            kbps = pick(rng, (16, 24, 32, 48, 64, 96))
        else:
            kbps = pick(rng, (8, 12, 16, 24, 32, 48, 64, 96))
        config.update(codec=name, kbps=kbps)
    if "loss" in effects:
        rng = rng_for(seed, "loss")
        modes = ("plc", "fec") if name == "opus" else ("zero", "repeat")
        config.update(
            loss_rate=pick(rng, (0.03, 0.09, 0.15)),
            max_burst=pick(rng, (1, 4, 10)),
            receiver=pick(rng, modes),
        )
    return config


def _pattern(n: int, seed: int, config: dict) -> np.ndarray:
    lost = np.zeros(n, dtype=bool)
    if n < 2 or "loss_rate" not in config:
        return lost
    rng = rng_for(seed, "bursts")
    count = min(n - 1, max(1, round(n * config["loss_rate"])))
    remaining = count
    lengths = []
    while remaining:
        length = min(remaining, int(rng.integers(1, config["max_burst"] + 1)))
        lengths.append(length)
        remaining -= length
    # Draw distinct gaps in the stream of received frames. Bursts cannot join or overlap.
    gaps = np.sort(rng.choice(n - count + 1, len(lengths), replace=False))
    offset = 0
    for start, size in zip(gaps, lengths, strict=True):
        lost[start + offset : start + offset + size] = True
        offset += size
    return lost


def _erase(x: np.ndarray, rate: int, lost: np.ndarray, receiver: str) -> np.ndarray:
    y = x.copy()
    for i in np.flatnonzero(lost):
        start = round(int(i) * rate / 50)
        stop = min(x.size, round((int(i) + 1) * rate / 50))
        if receiver == "zero" or i == 0:
            y[start:stop] = 0
        else:
            previous = y[round((int(i) - 1) * rate / 50) : start]
            y[start:stop] = 0.72 * np.resize(previous, stop - start)
    return y


def _wav_codec(x: np.ndarray, name: str, rate: int) -> np.ndarray:
    # ADPCM stores whole blocks. Trim the final block back to the input length.
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(x, -1, 1), rate, format="WAV", subtype=_WAV[name])
    buffer.seek(0)
    decoded, _ = sf.read(buffer, dtype="float64")
    if decoded.size < x.size:
        raise RuntimeError(f"Incomplete {name} decode")
    return decoded[: x.size]


def _ffmpeg(x: np.ndarray, name: str, kbps: int) -> tuple[np.ndarray, int]:
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError(f"The {name} codec requires ffmpeg on PATH")
    codec, suffix = {"mp3": ("libmp3lame", "mp3"), "aac": ("aac", "m4a")}[name]
    pcm = ["-f", "f32le", "-ar", "24000", "-ac", "1"]
    base = [executable, "-nostdin", "-v", "error", "-threads", "1"]
    # Seekable containers carry priming information, unlike raw streaming ADTS.
    with tempfile.TemporaryDirectory(prefix="speech-degrade-") as folder:
        path = str(Path(folder) / f"stream.{suffix}")
        try:
            subprocess.run(
                [*base, *pcm, "-i", "pipe:0", "-c:a", codec, "-b:a", f"{kbps}k", path],
                input=x.astype("<f4").tobytes(),
                capture_output=True,
                check=True,
                timeout=60,
            )
            result = subprocess.run(
                [*base, "-i", path, *pcm, "pipe:1"], capture_output=True, check=True, timeout=60
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"ffmpeg failed for {name} at {kbps} kbps") from exc
    decoded = np.frombuffer(result.stdout, dtype="<f4").astype(np.float64)
    if not decoded.size or not np.isfinite(decoded).all():
        raise RuntimeError("Codec returned no usable samples")
    corr = signal.correlate(decoded, x, method="fft")
    center = x.size - 1
    first = max(0, center - 4096)
    best = first + int(np.argmax(corr[first : center + 4097]))
    floor = 0.25 * np.linalg.norm(x) * np.linalg.norm(decoded)
    lag = best - center if corr[best] > floor and corr[center] < 0.97 * corr[best] else 0
    return np.pad(decoded[max(0, lag) :], (max(0, -lag), x.size))[: x.size], lag


def apply(x: np.ndarray, rate: int, seed: int, config: dict) -> tuple[np.ndarray, dict]:
    name = config.get("codec")
    if not config:
        return x, {}
    receiver = config.get("receiver")
    frames = (50 * x.size + rate - 1) // rate
    lost = _pattern(frames, seed, config)
    report = dict(missing=np.flatnonzero(lost).tolist(), frames=frames)
    if name:
        if name in ("ima_adpcm", "ms_adpcm"):
            inner = 250 * config["kbps"]  # four bits per sample, excluding block headers
        else:
            inner = {"mulaw": 8000, "alaw": 8000, "opus": 48000, "mp3": 24000, "aac": 24000}[name]
        report["codec_rate"] = inner
        wave = convert(x, rate, inner)
        if name == "opus":
            wave, stats = _opus.transmit(wave, config["kbps"], lost, receiver == "fec")
            report.update(stats)
        elif name in ("mp3", "aac"):
            wave, report["alignment_samples"] = _ffmpeg(wave, name, config["kbps"])
        else:
            wave = _wav_codec(wave, name, inner)
        x = convert(wave, inner, rate, len(x))
    if receiver in ("zero", "repeat"):
        x = _erase(x, rate, lost, receiver)
    return x, report
