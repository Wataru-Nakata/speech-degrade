# speech-degrade

Create time-aligned, degraded speech for training and testing speech restoration models. Start with a mono NumPy array. No corpus download, model weights or GPU are required.

- **Noise** mixes up to three sources from 17 procedural families or your own categorized recordings. The built-in sources contain no speech or music.
- **Rooms** place the talker and dry sources at different points around one microphone. Choose from eight randomized room profiles or supply measured impulse responses.
- **Coverage** includes all 256 subsets of eight effects in every aligned 512-example cycle. You can also request an exact combination.
- **Replay** checks the input, sampled parameters, asset choices and output. A sample depends on its seed and index, so worker scheduling can change without changing the plan.

## Install

Python 3.10+ with NumPy, SciPy and SoundFile. Install the [v0.1.0 release](https://github.com/Wataru-Nakata/speech-degrade/releases/tag/v0.1.0) in an active environment.

```sh
uv pip install https://github.com/Wataru-Nakata/speech-degrade/releases/download/v0.1.0/speech_degrade-0.1.0-py3-none-any.whl
```

The same wheel URL works with `pip install`. On platforms where SoundFile ships without libsndfile, install the system library. The optional Opus, MP3 and AAC paths have [additional requirements](docs/effects.md#codecs-and-loss).

## Python

```python
import json
import soundfile as sf
from speech_degrade import Augmenter, degrade

x, rate = sf.read("speech.wav", dtype="float32")
y = degrade(x, rate, seed=42, effects=["room", "noise", "clip"])
sf.write("example.wav", y, rate, subtype="FLOAT")

aug = Augmenter(seed=42, snr_db=(-5, 35))
result = aug(x, rate, index=0)
trace = json.loads(json.dumps(result.trace, allow_nan=False))
repeated = aug.replay(x, rate, trace)
print(trace["plan"]["effects"])
```

Use finite, normalized floating-point samples in `[-1, 1]` of shape `[samples]`. The returned audio is mono float32 at the same sample rate and length. A silent input remains silent. Supported rates are 8, 11.025, 12, 16, 22.05, 24, 32, 44.1, 48, 88.2 and 96 kHz.

For a dataset, reuse one `Augmenter` and pass each example a different stable integer `index`. Use a global index across workers. A new index range gives a new set of draws for a subsequent epoch. Passing `effects=[]` selects identity. Omitting `effects` selects the schedule, including clean controls. Draw a recipe with `aug.plan(index)` before opening any audio.

## Command line

```sh
speech-degrade apply speech.wav degraded.wav --seed 42 --index 0 --trace trace.json
speech-degrade apply speech.wav copy.wav --seed 42 --replay trace.json
speech-degrade apply speech.wav custom.wav --effects room,noise,band,codec --snr-db 5 15
speech-degrade coverage --seed 42 --count 512
```

Choose unused output names. The CLI writes 32-bit float WAV. Replaying requires the same input, seed, configuration, library order and software environment. A trace is a verification record. Edited parameters are rejected. Traces include asset IDs, so review them before sharing.

## Bring your own recordings

```python
from speech_degrade import Augmenter, Library

library = Library.from_directory("assets")
print(library.summary())
aug = Augmenter(seed=42, library=library, recorded_noise=0.7, measured_rooms=0.5)
print(aug.coverage(512)["measured_rooms"])
```

Place files under `assets/noise/<corpus>/<category>/` and `assets/rir/<corpus>/<room>/<mic>/`. A [JSONL manifest](docs/assets.md) also supports tagged indoor and outdoor recordings, dry sources, known direct arrivals and indexed tar members. You supply the data and its usage rights. Audio content is never fetched over the network.

## What coverage means

`room → noise → eq → dynamics → clip → band → codec → loss` is the signal order. Opus losses happen during decoding. A complete cycle includes 25 identity and 64 single-effect controls. Room and noise co-occur in 192 of 512 plans (37.5%). Some combinations deliberately stress a model. These frequencies are design choices. They do not estimate the prevalence of real recording conditions or predict restoration quality.

See [the simulation model](docs/effects.md) for level conventions, room assumptions and codec behavior. Inspect the plans with `coverage` and run [the render audit](examples/audit.py) for actual waveforms and decay measurements.

## Development

```sh
uv venv
uv pip install -e . --group dev
uv run --no-sync pytest
uv run --no-sync python examples/audit.py
uv build
```

To include native codecs, install libopus and FFmpeg with libmp3lame and AAC encoding. Run `SPEECH_DEGRADE_TEST_CODECS=1 uv run --no-sync pytest` and `uv run --no-sync python examples/audit.py --native`. The audit renders a synthetic probe twice per plan, checks output length and exact replay, and reports room decay measurements. It does not save audio.

## License

[MIT](LICENSE) for the code. Third-party libraries, codecs and user-supplied recordings retain their respective terms.
