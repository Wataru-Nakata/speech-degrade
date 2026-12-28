"""Render 512 plans twice with a deterministic, synthetic test signal."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import signal

from speech_degrade import CODECS, ROOM_TYPES, Augmenter, Library

RATE = 24000


def percentiles(values: list) -> list[float]:
    return np.round(np.percentile(values, [10, 50, 90]), 5).tolist() if values else []


def room_stats(seed: int) -> dict:
    # Measure the actual rendered impulse, including the same time alignment as a training example.
    probe = np.zeros(3 * RATE)
    probe[0] = 1.0
    report = {}
    for name in ROOM_TYPES:
        aug = Augmenter(seed=seed, room_types=[name])
        t20, drr, nominal = [], [], []
        for i in range(16):
            result = aug(probe, RATE, index=i, effects=["room"])
            h = result.audio.astype(np.float64)
            energy = np.cumsum(h[::-1] ** 2)[::-1]
            decay = 10 * np.log10(np.maximum(energy / energy[0], 1e-15))
            region = np.flatnonzero((decay <= -5) & (decay >= -25))
            if region.size >= 8:
                slope = np.polyfit(region / RATE, decay[region], 1)[0]
                if slope < 0:
                    t20.append(float(-60 / slope))
            late = energy[round(0.0025 * RATE)]
            drr.append(float(10 * np.log10((energy[0] - late) / late)))
            nominal.append(result.trace["plan"]["room"]["rt60_s"][1])
        report[name] = dict(
            nominal_mid_s=percentiles(nominal),
            broadband_t20_s=percentiles(t20),
            fitted=len(t20),
            early_to_late_db=percentiles(drr),
        )
    return report


def audit(aug: Augmenter) -> dict:
    rng = np.random.default_rng(15)
    x = rng.normal(0, 0.08, int(1.25 * RATE))
    x = signal.sosfilt(signal.butter(4, [100, 7000], fs=RATE, btype="bandpass", output="sos"), x)
    x[len(x) // 3 : len(x) // 2] = 0
    x = x.astype(np.float32)
    report = aug.coverage()
    counts = Counter()
    masks, rooms, recordings = set(), set(), set()
    errors, limited = [], 0
    for i in range(report["count"]):
        result = aug(x, RATE, index=i)
        trace = json.loads(json.dumps(result.trace, allow_nan=False))
        plan = trace["plan"]
        masks.add(tuple(plan["effects"]))
        if result.audio.shape != x.shape or not np.isfinite(result.audio).all():
            raise RuntimeError(f"Invalid render at index {i}")
        if np.max(np.abs(result.audio)) > 1 or not np.any(result.audio):
            raise RuntimeError(f"Invalid level at index {i}")
        replay = aug.replay(x, RATE, trace)
        np.testing.assert_array_equal(replay.audio, result.audio)
        counts["verified_replays"] += 1
        if np.array_equal(result.audio, x):
            counts["unchanged"] += 1
            if plan["effects"]:
                counts["unchanged_nonempty"] += 1
        else:
            counts["changed"] += 1
        if plan.get("room", {}).get("kind") == "measured":
            rooms.add((plan["room"]["corpus"], plan["room"]["room"]))
        if "noise" in plan:
            for layer in plan["noise"]["layers"]:
                if layer["kind"] == "recorded":
                    recordings.add(layer["id"])
            if trace["mix"]["gain_limited"]:
                limited += 1
            else:
                errors.append(abs(trace["mix"]["active_snr_db"] - plan["noise"]["snr_db"]))
    counts["distinct_subsets"] = len(masks)
    counts["measured_rooms"] = len(rooms)
    counts["recordings"] = len(recordings)
    counts["limited_snr"] = limited
    return dict(
        rendered=dict(counts),
        max_unlimited_snr_error_db=max(errors, default=None),
        coverage={k: v for k, v in report.items() if k not in ("pairs", "triples")},
        room_and_noise=report["pairs"]["room+noise"],
        room_noise_codec=report["triples"]["room+noise+codec"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scene-probability", type=float, default=0.2)
    parser.add_argument("--native", action="store_true", help="Also require libopus and ffmpeg")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--recorded-noise", type=float)
    args = parser.parse_args()
    library = None
    if args.library:
        load = Library.from_directory if args.library.is_dir() else Library.from_manifest
        library = load(args.library)
    options = dict(codecs=CODECS) if args.native else {}
    aug = Augmenter(
        seed=args.seed,
        library=library,
        recorded_noise=args.recorded_noise,
        scene_probability=args.scene_probability,
        **options,
    )
    report = audit(aug)
    report["synthetic_room_percentiles_10_50_90"] = room_stats(args.seed)
    if library is not None:
        report["library"] = library.summary()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
