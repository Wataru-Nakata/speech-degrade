"""WebDataset sample conventions shared by local asset shards and online augmentation."""

import io
import json
import tarfile
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

from ._schedule import derive

if TYPE_CHECKING:
    from .pipeline import Augmenter


def _audio_field(fields: Mapping, audio_key: str | None) -> str:
    if audio_key is not None:
        if not isinstance(audio_key, str) or not audio_key or audio_key not in fields:
            raise ValueError(f"Missing audio field {audio_key!r}")
        return audio_key
    names = [name for name in fields if name.rsplit(".", 1)[-1].lower() in ("wav", "flac", "ogg")]
    if len(names) != 1:
        raise ValueError(f"Expected one WAV, FLAC or OGG field, found {names}. Specify audio_key")
    return names[0]


def shard_paths(shards: str | Path | Iterable[str | Path]) -> Iterator[Path]:
    sources = [shards] if isinstance(shards, (str, Path)) else shards
    for source in sources:
        path = Path(source).resolve(strict=True)
        if path.is_dir():
            files = sorted(path.glob("*.tar"))
            if not files:
                raise ValueError(f"No WebDataset shards in {path}")
            for file in files:
                if not file.is_file() or not file.resolve().is_relative_to(path):
                    raise ValueError(f"Expected a shard inside {path}: {file}")
                yield file
        elif path.is_file():
            yield path
        else:
            raise ValueError(f"Expected a local file or directory: {path}")


def _samples(archive: tarfile.TarFile) -> Iterator[tuple[str, dict[str, tarfile.TarInfo]]]:
    """Group consecutive members by the basename before its first dot, as in WebDataset."""
    key = ""
    fields = {}
    for member in archive:
        # Retain only the current sample even on Python versions that cache every tar header.
        archive.members.clear()
        top = member.name.partition("/")[0]
        if member.isdir() or (top.startswith("__") and top.endswith("__")):
            continue
        if not member.isfile() or member.sparse is not None:
            raise ValueError(f"Expected a regular, non-sparse member: {member.name}")
        parent, slash, filename = member.name.rpartition("/")
        stem, dot, field = filename.partition(".")
        if not dot or not stem or not field:
            continue
        if member.name.startswith("/") or ".." in parent.split("/") or "\\" in member.name:
            raise ValueError(f"Invalid WebDataset member name: {member.name}")
        prefix = parent + slash + stem
        if key != prefix:
            if fields:
                yield key, fields
            key, fields = prefix, {}
        field = field.lower()
        if field in fields:
            raise ValueError(f"Duplicate field {field!r} for {key}")
        fields[field] = member
    if fields:
        yield key, fields


def _metadata(archive: tarfile.TarFile, member: tarfile.TarInfo) -> dict:
    if not 0 < member.size <= 2**20:
        raise ValueError("Expected a nonempty JSON object up to 1 MiB")
    with archive.extractfile(member) as stream:
        row = json.load(stream)
    if not isinstance(row, dict):
        raise ValueError("Expected a JSON object")
    return row


def assets(path: Path, audio_key: str | None) -> Iterator[tuple[str, tarfile.TarInfo, dict]]:
    try:
        with tarfile.open(path, "r:") as archive:
            for key, fields in _samples(archive):
                try:
                    member = fields[_audio_field(fields, audio_key)]
                    labels = _metadata(archive, fields["json"]) if "json" in fields else {}
                except ValueError as exc:
                    raise ValueError(f"Sample {key!r}: {exc}") from exc
                yield key, member, labels
    except tarfile.TarError as exc:
        raise ValueError(f"Expected an uncompressed tar shard at {path}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"Invalid WebDataset shard {path}: {exc}") from exc


def augment_sample(
    sample: dict,
    *,
    augmenter: "Augmenter",
    epoch: int,
    audio_key: str | None,
    effects: tuple[str, ...] | None,
) -> dict:
    key = sample.get("__key__") if isinstance(sample, Mapping) else None
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Expected a nonempty WebDataset __key__")
    conflicts = {"clean", "degraded", "sample_rate", "trace"}.intersection(sample)
    if conflicts:
        raise ValueError(f"WebDataset sample {key!r} already contains {sorted(conflicts)}")
    try:
        audio = sample[_audio_field(sample, audio_key)]
        if isinstance(audio, bytes):
            clean, rate = sf.read(io.BytesIO(audio), dtype="float32")
        elif isinstance(audio, tuple) and len(audio) == 2:
            clean, rate = np.asarray(audio[0]), audio[1]
            if clean.ndim == 2 and clean.shape[0] == 1:
                clean = clean[0]
        else:
            raise ValueError("Expected encoded audio bytes or a (waveform, sample_rate) pair")
        # Shuffling, splitting across workers and moving shards must not change a draw.
        index = derive(epoch, f"webdataset/{key}")
        result = augmenter(clean, rate, index=index, effects=effects)
    except (ValueError, TypeError, sf.SoundFileError) as exc:
        raise ValueError(f"WebDataset sample {key!r}: {exc}") from exc
    return {
        **sample,
        "clean": clean,
        "degraded": result.audio,
        "sample_rate": int(rate),
        "trace": result.trace,
    }
