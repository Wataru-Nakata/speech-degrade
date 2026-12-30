"""Command line interface for inspecting the sampler and processing a single file."""

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf

from ._channel import PORTABLE
from ._schedule import DEFAULT_COUNT, DEFAULT_SCENE_PROBABILITY
from .library import Library
from .pipeline import Augmenter


def _arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="speech-degrade")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--seed", type=int, default=0)
    shared.add_argument(
        "--scene-probability",
        type=float,
        default=DEFAULT_SCENE_PROBABILITY,
        help="Probability of a contextual scene (default %(default)s)",
    )
    shared.add_argument(
        "--library", type=Path, help="Asset directory, JSONL manifest, WebDataset tar or shard directory"
    )
    shared.add_argument(
        "--recorded-noise",
        type=float,
        help="Recording probability per layer (default 1 from URGENT_ROOT, 0 for synthetic only)",
    )
    shared.add_argument("--measured-rooms", type=float, help="Probability per reverberant scene")
    shared.add_argument("--max-sources", type=int, default=3, help="Maximum noise layers, 1 to 3")
    shared.add_argument("--snr-db", type=float, nargs=2, default=(-5.0, 35.0), metavar=("LOW", "HIGH"))
    shared.add_argument("--codecs", default=",".join(PORTABLE), help="Comma-separated codec names")
    commands = parser.add_subparsers(dest="command", required=True)
    coverage = commands.add_parser("coverage", parents=[shared], help="Audit plans without rendering")
    coverage.add_argument("--count", type=int, default=DEFAULT_COUNT)
    coverage.add_argument("--start", type=int, default=0)
    apply = commands.add_parser("apply", parents=[shared], help="Write a mono float WAV")
    apply.add_argument("input", type=Path)
    apply.add_argument("output", type=Path)
    apply.add_argument("--trace", type=Path, help="Write a JSON trace")
    group = apply.add_mutually_exclusive_group()
    group.add_argument("--replay", type=Path, help="Verify and reproduce an earlier trace")
    group.add_argument("--effects", help="Exact comma-separated effects, or 'identity'")
    apply.add_argument("--index", type=int)
    return parser


def _run(args: argparse.Namespace) -> None:
    library = None
    if args.library is not None:
        if args.library.is_dir():
            if any((args.library / kind).is_dir() for kind in ("noise", "rir")):
                library = Library.from_directory(args.library)
            else:
                library = Library.from_webdataset(args.library)
        elif args.library.suffix.lower() == ".tar":
            library = Library.from_webdataset(args.library)
        else:
            library = Library.from_manifest(args.library)
    augmenter = Augmenter(
        seed=args.seed,
        scene_probability=args.scene_probability,
        library=library,
        recorded_noise=args.recorded_noise,
        measured_rooms=args.measured_rooms,
        codecs=args.codecs.split(","),
        max_sources=args.max_sources,
        snr_db=args.snr_db,
    )
    if args.command == "coverage":
        print(json.dumps(augmenter.coverage(args.count, start=args.start), indent=2, allow_nan=False))
        return
    if args.output.suffix.lower() != ".wav":
        raise ValueError("Output must have the .wav extension")
    if args.trace and args.output.resolve() == args.trace.resolve():
        raise ValueError("Use different output and trace files")
    for target in (args.output, args.trace):
        if target and (target.exists() or not target.parent.is_dir()):
            raise ValueError(f"Expected a new file in an existing directory: {target}")
    x, rate = sf.read(args.input, dtype="float64")
    if args.replay:
        if args.index is not None:
            raise ValueError("The replay trace already specifies the index")
        trace = json.loads(args.replay.read_text(encoding="utf-8"))
        result = augmenter.replay(x, rate, trace)
    else:
        effects = None
        if args.effects is not None:
            effects = [] if args.effects == "identity" else args.effects.split(",")
        result = augmenter(x, rate, index=args.index or 0, effects=effects)
    payload = json.dumps(result.trace, indent=2, allow_nan=False)
    with sf.SoundFile(
        args.output, mode="x", samplerate=rate, channels=1, format="WAV", subtype="FLOAT"
    ) as f:
        f.write(result.audio)
    if args.trace:
        with args.trace.open("x", encoding="utf-8") as out:
            out.write(payload + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = _arguments()
    try:
        _run(parser.parse_args(argv))
    except (OSError, ValueError, TypeError, RuntimeError, FloatingPointError) as exc:
        print(f"speech-degrade: {exc}", file=sys.stderr)
        return 2
    return 0
