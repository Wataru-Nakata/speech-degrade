"""Public probability controls, stateless planning, rendering and checked replay."""

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from itertools import combinations

import numpy as np

from . import _channel, _device, _webdataset, noise, rooms
from ._audio import rms, waveform
from ._schedule import (
    DEFAULT_COUNT,
    DEFAULT_SCENE_PROBABILITY,
    EFFECTS,
    check_id,
    derive,
    rng_for,
    select,
)
from .library import Library


@dataclass(frozen=True)
class Result:
    """Normalized mono float32 samples and JSON-compatible provenance."""

    audio: np.ndarray
    trace: dict


def _probability(value: float | None, available: bool, label: str, default: float) -> float:
    if value is None:
        return default if available else 0.0
    if not 0 <= value <= 1 or (value > 0 and not available):
        raise ValueError(
            f"{label} must be in [0, 1] and requires a corresponding library for values > 0"
        )
    return float(value)


def _options(selected: Sequence[str], known: tuple[str, ...]) -> tuple[str, ...]:
    result = tuple(selected)
    if not result or len(set(result)) != len(result) or any(item not in known for item in result):
        raise ValueError(f"Expected a nonempty sequence of unique names from {known}")
    return result


def _fingerprint(x: np.ndarray) -> str:
    return sha256(x.astype("<f8", copy=False).tobytes()).hexdigest()


def _headroom(x: np.ndarray) -> tuple[np.ndarray, float]:
    gain = 1.0 / max(1.0, float(np.max(np.abs(x))))
    return x * gain, gain


class Augmenter:
    """Index scenes by (seed, index) independently of worker order.

    Noise comes from URGENT_ROOT by default. Pass recorded_noise=0 for procedural noise.
    The mixed schedule draws independent effects by default on 80% of examples.
    Set scene_probability to 0 or 1 for pure independent or contextual sampling.
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        scene_probability: float = DEFAULT_SCENE_PROBABILITY,
        library: Library | None = None,
        recorded_noise: float | None = None,
        measured_rooms: float | None = None,
        noise_types: Sequence[str] = noise.NOISE_TYPES,
        room_types: Sequence[str] = rooms.ROOM_TYPES,
        max_sources: int = 3,
        snr_db: tuple[float, float] = (-5.0, 35.0),
        codecs: Sequence[str] = _channel.PORTABLE,
    ):
        self.seed = check_id(seed, "seed")
        if isinstance(scene_probability, bool) or not 0 <= scene_probability <= 1:
            raise ValueError("scene_probability must be in [0, 1]")
        self.scene_probability = float(scene_probability)
        self.library = library if library is not None else Library()
        self.recorded_noise = _probability(
            recorded_noise, library is None or bool(library._noise), "recorded_noise", 1.0
        )
        self.measured_rooms = _probability(
            measured_rooms, bool(self.library._rooms), "measured_rooms", 0.5
        )
        self.noise_types = _options(noise_types, noise.NOISE_TYPES)
        self.room_types = _options(room_types, rooms.ROOM_TYPES)
        self.codecs = _options(codecs, _channel.CODECS)
        if type(max_sources) is not int or not 1 <= max_sources <= 3:
            raise ValueError("max_sources must be 1, 2 or 3")
        if len(snr_db) != 2 or not -60 <= snr_db[0] <= snr_db[1] <= 100:
            raise ValueError("snr_db must be an ordered range within [-60, 100]")
        self.max_sources = max_sources
        self.snr_db = float(snr_db[0]), float(snr_db[1])

    def plan(self, index: int = 0, *, effects: Iterable[str] | None = None) -> dict:
        """Sample the full recipe without opening recordings or running codecs."""
        index = check_id(index, "index")
        scene, names = select(self.seed, index, effects, scene_probability=self.scene_probability)
        key = derive(self.seed, f"example/{index}")
        plan = dict(seed=self.seed, index=index, scene=scene, effects=names)
        if effects is None:
            plan["scene_probability"] = self.scene_probability
        sources = 1
        if "noise" in names:
            # Load once, and keep room-only and other noise-free plans independent of the corpus.
            if self.recorded_noise and not self.library._noise:
                self.library = Library.from_urgent()
            plan["noise"] = noise.draw(
                rng_for(key, "noise"),
                scene,
                self.library,
                self.recorded_noise,
                self.noise_types,
                self.max_sources,
                self.snr_db,
            )
            sources += sum(layer["dry"] for layer in plan["noise"]["layers"])
        if "room" in names:
            rng = rng_for(key, "room")
            if rng.random() < self.measured_rooms:
                plan["room"] = self.library._draw_room(rng, sources)
            else:
                plan["room"] = rooms.draw(rng, sources, self.room_types)
        plan["device"] = _device.draw(key, names, scene)
        plan["channel"] = _channel.draw(key, names, self.codecs)
        return plan

    def __call__(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        index: int = 0,
        effects: Iterable[str] | None = None,
    ) -> Result:
        """Degrade one normalized floating-point mono array. An empty effects list is identity."""
        x = waveform(audio, sample_rate)
        plan = self.plan(index, effects=effects)
        return self._render(x, int(sample_rate), plan)

    def webdataset(
        self,
        *,
        epoch: int = 0,
        audio_key: str | None = None,
        effects: Iterable[str] | None = None,
    ) -> Callable[[dict], dict]:
        """Build a picklable WebDataset .map() transform keyed by (epoch, __key__).

        Preserve the input fields and add clean, degraded, sample_rate and trace.
        Use audio_key to select a field when a sample contains several audio tracks.
        """
        return partial(
            _webdataset.augment_sample,
            augmenter=self,
            epoch=check_id(epoch, "epoch"),
            audio_key=audio_key,
            effects=None if effects is None else tuple(effects),
        )

    def _render(self, x: np.ndarray, rate: int, plan: dict) -> Result:
        seed = derive(plan["seed"], f"example/{plan['index']}")
        trace = dict(schema=1, plan=plan, sample_rate=rate, samples=len(x), input_sha256=_fingerprint(x))
        room = plan.get("room")
        if not np.any(x):
            trace["silence"] = True
        else:
            if room:
                impulse, trace["foreground_rir"] = rooms.impulse(room, 0, rate, seed, self.library)
                x = rooms.convolve(x, impulse)
            if "noise" in plan:
                total = np.zeros_like(x)
                trace["layers"] = []
                position = 0
                for i, layer in enumerate(plan["noise"]["layers"]):
                    y, info = noise.source(layer, i, seed, len(x), rate, self.library)
                    if room and layer["dry"]:
                        position += 1
                        impulse, info["rir"] = rooms.impulse(room, position, rate, seed, self.library)
                        y = rooms.convolve(y, impulse)
                    level = rms(y)
                    if level < 1e-12:
                        raise ValueError("A noise layer was silent")
                    total += y * (10 ** (layer["relative_db"] / 20) / level)
                    trace["layers"].append(info)
                x, trace["mix"] = noise.mix(x, total, rate, plan["noise"]["snr_db"])
            x, trace["device"] = _device.apply(x, rate, plan["device"])
            x, trace["pre_channel_gain"] = _headroom(x)
            x, trace["channel"] = _channel.apply(x, rate, seed, plan["channel"])
            x, trace["output_gain"] = _headroom(x)
        if len(x) != trace["samples"] or not np.isfinite(x).all():
            raise FloatingPointError("Invalid output samples")
        output = x.astype(np.float32)
        trace["output_sha256"] = _fingerprint(output)
        return Result(output, trace)

    def replay(self, audio: np.ndarray, sample_rate: int, trace: dict) -> Result:
        """Reconstruct using the configured library and verify input, recipe and output."""
        x = waveform(audio, sample_rate)
        if not isinstance(trace, dict) or trace.get("schema") != 1:
            raise ValueError("Invalid trace schema")
        if trace.get("sample_rate") != sample_rate or trace.get("input_sha256") != _fingerprint(x):
            raise ValueError("Input audio or sample rate changed")
        saved = trace.get("plan")
        if not isinstance(saved, dict) or "index" not in saved:
            raise ValueError("Invalid trace plan")
        custom = saved.get("effects") if saved.get("scene") == "custom" else None
        # Never open a file, start an executable or set a DSP parameter from trace data.
        plan = self.plan(saved["index"], effects=custom)
        if saved != plan:
            raise ValueError("Recipe mismatch. Check the seed, settings and library index")
        result = self._render(x, int(sample_rate), plan)
        if result.trace != trace:
            raise ValueError("Replay mismatch. Check assets, software versions and trace integrity")
        return result

    def coverage(self, count: int = DEFAULT_COUNT, *, start: int = 0) -> dict:
        """Count planned subsets, co-occurrences, locations and noise layers without rendering."""
        start = check_id(start, "start")
        if check_id(count, "count") == 0 or start + count > 2**64:
            raise ValueError("Expected at least one index in the unsigned 64-bit range")
        masks, locations, files, categories, responses = set(), set(), set(), set(), set()
        orders, effects, scenes, layers = Counter(), Counter(), Counter(), Counter()
        profiles, sources, codecs, receivers = Counter(), Counter(), Counter(), Counter()
        pairs = Counter({"+".join(c): 0 for c in combinations(EFFECTS, 2)})
        triples = Counter({"+".join(c): 0 for c in combinations(EFFECTS, 3)})
        for index in range(start, start + count):
            plan = self.plan(index)
            names = plan["effects"]
            masks.add(tuple(names))
            orders[len(names)] += 1
            scenes[plan["scene"]] += 1
            effects.update(names)
            pairs.update("+".join(c) for c in combinations(names, 2))
            triples.update("+".join(c) for c in combinations(names, 3))
            if "noise" in plan:
                layers[len(plan["noise"]["layers"])] += 1
                for layer in plan["noise"]["layers"]:
                    if layer["kind"] == "recorded":
                        files.add(layer["id"])
                        categories.add((layer["corpus"], layer["category"]))
                    else:
                        sources[layer["category"]] += 1
            if "room" in plan:
                room = plan["room"]
                if room["kind"] == "measured":
                    locations.add((room["corpus"], room["room"]))
                    responses.update(room["paths"])
                else:
                    profiles[room["profile"]] += 1
            channel = plan["channel"]
            if "codec" in channel:
                codecs[channel["codec"]] += 1
            if "receiver" in channel:
                receivers[channel["receiver"]] += 1
        return dict(
            count=count,
            start=start,
            seed=self.seed,
            masks=len(masks),
            possible=2 ** len(EFFECTS),
            order=dict(sorted(orders.items())),
            effects=dict(effects),
            scenes=dict(scenes),
            pairs=dict(pairs),
            triples=dict(triples),
            layers=dict(layers),
            synthetic_noise=dict(sources),
            synthetic_rooms=dict(profiles),
            measured_rooms=len(locations),
            measured_responses=len(responses),
            recordings=len(files),
            recorded_categories=len(categories),
            codecs=dict(codecs),
            receivers=dict(receivers),
        )


def degrade(
    audio: np.ndarray,
    sample_rate: int,
    *,
    effects: Iterable[str] | None = None,
    **settings,
) -> np.ndarray:
    """Degrade one example with Augmenter settings. Reuse an Augmenter for datasets."""
    return Augmenter(**settings)(audio, sample_rate, effects=effects).audio
