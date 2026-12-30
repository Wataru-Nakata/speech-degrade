"""User-owned audio indexed by provenance, independent of the corpus size on disk."""

import io
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import _webdataset
from ._schedule import pick


@dataclass(frozen=True, slots=True)
class _File:
    path: Path
    offset: int | None = None
    size: int | None = None
    rate: int | None = None

    @classmethod
    def indexed(cls, path: Path, offset: int, size: int, shard_size: int) -> "_File":
        if type(offset) is not int or offset < 0 or type(size) is not int or not 0 < size <= 256 * 2**20:
            raise ValueError("Expected a byte offset and a size up to 256 MiB")
        if offset + size > shard_size:
            raise ValueError("Byte range extends beyond the shard")
        return cls(path, offset, size)

    def open(self) -> sf.SoundFile:
        if self.offset is None:
            return sf.SoundFile(self.path)
        # Indexed audio in an uncompressed tar. Never extract paths from an archive.
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            data = stream.read(self.size)
        if len(data) != self.size:
            raise ValueError("Truncated audio record")
        return sf.SoundFile(io.BytesIO(data))


def _name(row: dict, field: str) -> str:
    name = row.get(field)
    if not isinstance(name, str) or not name.strip() or name.startswith(("/", "\\")) or "\x00" in name:
        raise ValueError(f"Expected a nonempty relative {field}")
    return name


def _labels(path: Path) -> dict:
    match path.parts:
        case "noise", corpus, category, _:
            return dict(kind="noise", corpus=corpus, category=category)
        case "rir", corpus, room, mic, _:
            return dict(kind="rir", corpus=corpus, room=room, mic=mic)
    return {}


class Library:
    """An index of local environmental recordings and measured impulse responses.

    Audio is read only at render time.
    """

    def __init__(self):
        self._files: dict[str, _File] = {}
        self._dry: set[str] = set()
        self._onsets: dict[str, int] = {}
        self._noise: dict[str, dict[str, list[str]]] = {}
        self._by_environment: dict[str, dict[str, dict[str, list[str]]]] = {"indoor": {}, "outdoor": {}}
        self._rooms: dict[tuple[str, str], dict[str, list[str]]] = {}

    @classmethod
    def from_urgent(cls, root: str | Path | None = None) -> "Library":
        """Read the prepared URGENT training noise lists, relative to the recipe root."""
        root = Path(root or os.environ.get("URGENT_ROOT", ".")).expanduser().resolve()
        data = root / "data"
        # "scoures" is the spelling used by the official Track 1 recipe.
        main = data / "train_sources/noise_scoures.scp"
        wind = main.with_name("wind_noise_scoures.scp")
        if main.is_file():
            lists = [main, wind] if wind.is_file() else [main]
        elif (data / "noise_train.scp").is_file():
            lists = [data / "noise_train.scp"]
        else:
            raise FileNotFoundError(
                f"No URGENT training noise list under {data}. Set URGENT_ROOT to the prepared "
                "recipe root or use recorded_noise=0 (--recorded-noise 0) for synthetic noise."
            )
        result = cls()
        for file in lists:
            with file.open(encoding="utf-8") as rows:
                for i, line in enumerate(rows, 1):
                    if not line.strip():
                        continue
                    try:
                        uid, rate, path = line.strip().split(maxsplit=2)
                        hz = int(rate)
                        if (
                            not 1000 <= hz <= 384000
                            or path.endswith("|")
                            or "\x00" in line
                            or uid.startswith("/")
                        ):
                            raise ValueError
                    except ValueError as exc:
                        raise ValueError(f"Expected noise ID, rate and file path at {file}:{i}") from exc
                    key = f"{uid}@{hz}"
                    if key in result._files:
                        raise ValueError(f"Duplicate noise ID {key} at {file}:{i}")
                    result._files[key] = _File(root / path, rate=hz)
            if not result._files:
                raise ValueError(f"Empty URGENT training noise list: {file}")
        result._noise["urgent"] = {"train": list(result._files)}
        return result

    @classmethod
    def from_directory(cls, directory: str | Path) -> "Library":
        root = Path(directory).resolve(strict=True)
        result = cls()
        for kind in ("noise", "rir"):
            for file in sorted((root / kind).rglob("*")):
                if not file.is_file() or file.suffix.lower() not in (".wav", ".flac", ".ogg"):
                    continue
                rel = file.relative_to(root)
                labels = _labels(rel)
                if not labels:
                    raise ValueError(
                        f"Expected noise/corpus/category/file or rir/corpus/room/mic/file, got {rel}"
                    )
                result._add(root, dict(labels, id=rel.as_posix(), path=rel.as_posix()))
        if not result._files:
            raise ValueError("No noise or RIR files found in the library")
        return result

    @classmethod
    def from_webdataset(
        cls,
        shards: str | Path | Iterable[str | Path],
        *,
        audio_key: str | None = None,
        defaults: Mapping[str, object] | None = None,
    ) -> "Library":
        """Index local uncompressed tar files or directories of shards without decoding audio.

        Consecutive fields share a sample key. The optional JSON object supplies manifest
        labels, overriding defaults. The archive alone determines the ID and byte range.
        """
        result = cls()
        fallback = dict(defaults or {})
        for path in _webdataset.shard_paths(shards):
            shard_size = path.stat().st_size
            for key, member, metadata in _webdataset.assets(path, audio_key):
                labels = _labels(Path(key)) if "/" in key else {}
                row = fallback | labels | metadata
                row["id"] = key
                # Some banks group RIR sources by recording and receiver, and noise by scene.
                if "recording" in row and "receiver" in row:
                    row.setdefault("kind", "rir")
                    row.setdefault("room", row["recording"])
                    receiver = row["receiver"]
                    row.setdefault("mic", str(receiver) if type(receiver) is int else receiver)
                elif "scene" in row:
                    row.setdefault("kind", "noise")
                    row.setdefault("category", row["scene"])
                try:
                    asset = _File.indexed(path, member.offset_data, member.size, shard_size)
                    result._register(row, asset)
                except ValueError as exc:
                    raise ValueError(f"Invalid WebDataset sample {key!r} in {path}: {exc}") from exc
        if not result._files:
            raise ValueError("Empty WebDataset library")
        return result

    @classmethod
    def from_manifest(cls, manifest: str | Path) -> "Library":
        file = Path(manifest).resolve(strict=True)
        result = cls()
        with file.open(encoding="utf-8") as rows:
            for i, line in enumerate(rows, start=1):
                if line.strip():
                    try:
                        result._add(file.parent, json.loads(line))
                    except (ValueError, TypeError, OSError) as exc:
                        raise ValueError(f"Invalid manifest line {i}: {exc}") from exc
        if not result._files:
            raise ValueError("Empty library")
        return result

    def _add(self, root: Path, row: dict) -> None:
        if not isinstance(row, dict):
            raise ValueError("Expected an object")
        path = root / _name(row, "path")
        path = path.resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Audio must be a file inside the library")
        offset, size = row.get("offset"), row.get("size")
        if offset is not None or size is not None:
            asset = _File.indexed(path, offset, size, path.stat().st_size)
        else:
            asset = _File(path)
        self._register(row, asset)

    def _register(self, row: dict, asset: _File) -> None:
        key, corpus = _name(row, "id"), _name(row, "corpus")
        if key in self._files:
            raise ValueError(f"Duplicate ID {key}")
        self._files[key] = asset
        if row.get("kind") == "noise":
            if not isinstance(row.get("dry", False), bool):
                raise ValueError("dry must be a boolean")
            if row.get("dry"):
                self._dry.add(key)
            category = _name(row, "category")
            scene = row.get("environment", "any")
            if scene not in ("indoor", "outdoor", "any"):
                raise ValueError("environment must be indoor, outdoor or any")
            self._noise.setdefault(corpus, {}).setdefault(category, []).append(key)
            for label, mapping in self._by_environment.items():
                if scene in (label, "any"):
                    mapping.setdefault(corpus, {}).setdefault(category, []).append(key)
        elif row.get("kind") == "rir":
            if "direct_sample" in row:
                onset = row["direct_sample"]
                if type(onset) is not int or onset < 0:
                    raise ValueError("direct_sample must be a nonnegative integer")
                self._onsets[key] = onset
            mics = self._rooms.setdefault((corpus, _name(row, "room")), {})
            mics.setdefault(_name(row, "mic"), []).append(key)
        else:
            raise ValueError("kind must be noise or rir")

    def summary(self) -> dict:
        return {
            "recordings": sum(
                len(ids) for categories in self._noise.values() for ids in categories.values()
            ),
            "categories": sum(map(len, self._noise.values())),
            "noise_corpora": len(self._noise),
            "rooms": len(self._rooms),
            "microphones": sum(map(len, self._rooms.values())),
            "responses": sum(len(ids) for mics in self._rooms.values() for ids in mics.values()),
        }

    def _draw_noise(self, rng: np.random.Generator, used: set[str], scene: str) -> dict | None:
        # Context is a preference. A single-environment library still works in all scenes.
        location = {"call": "indoor", "street": "outdoor"}.get(scene, scene)
        pool = self._by_environment.get(location) or self._noise
        # Sample the corpus and category before the recording, even in very skewed banks.
        available = {
            corpus: [
                category
                for category, ids in groups.items()
                if len(ids) > len(used) or any(key not in used for key in ids)
            ]
            for corpus, groups in pool.items()
        }
        corpora = [corpus for corpus, categories in available.items() if categories]
        if not corpora:
            return None
        corpus = pick(rng, corpora)
        category = pick(rng, available[corpus])
        keys = pool[corpus][category]
        key = pick(rng, keys)
        if key in used:
            key = pick(rng, [other for other in keys if other not in used])
        used.add(key)
        return dict(kind="recorded", corpus=corpus, category=category, id=key, dry=key in self._dry)

    def _draw_room(self, rng: np.random.Generator, sources: int) -> dict:
        corpus, room = pick(rng, list(self._rooms))
        mics = self._rooms[corpus, room]
        mic = pick(rng, list(mics))
        ids = mics[mic]
        # Draw the foreground first. Adding sources must not move the speaker.
        paths = [pick(rng, ids)]
        if sources > 1 and len(ids) > 1:
            remaining = [key for key in ids if key != paths[0]]
            order = rng.choice(len(remaining), min(sources - 1, len(remaining)), replace=False)
            paths.extend(remaining[i] for i in order)
        return dict(
            kind="measured",
            corpus=corpus,
            room=room,
            mic=mic,
            paths=[paths[i % len(paths)] for i in range(sources)],
            reused=sources > len(paths),
        )
