# speech-degrade

Create time-aligned, degraded speech for training and testing speech restoration models. Start with a mono NumPy array. The default uses your prepared URGENT training noises. A synthetic mode runs without any recordings. Both run on CPU.

- **Noise** mixes up to three clips from the [URGENT Challenge](https://urgent-challenge.github.io/urgent2026/track1/) training list. You can substitute another library or use 17 procedural noise families.
- **Rooms** use [pyroomacoustics](https://pyroomacoustics.readthedocs.io/en/stable/pyroomacoustics.room.html) for direct sound and early reflections, followed by a frequency-dependent diffuse tail. Measured responses are also supported.
- **Sampling** mixes independent effects (80% probability) and contextual scenes (20%).
- **Replay** checks the input, sampled parameters, asset choices and output. A sample depends on its seed and index, so worker scheduling can change without changing the plan.

## Install

Python 3.10+ with NumPy, SciPy, SoundFile and pyroomacoustics. Install the [v0.3.0 release](https://github.com/Wataru-Nakata/speech-degrade/releases/tag/v0.3.0) in an active environment.

```sh
uv pip install https://github.com/Wataru-Nakata/speech-degrade/releases/download/v0.3.0/speech_degrade-0.3.0-py3-none-any.whl
```

The same wheel URL works with `pip install`. On platforms where SoundFile ships without libsndfile, install the system library. The optional Opus, MP3 and AAC paths have [additional requirements](docs/effects.md#codecs-and-loss).

## Noise setup

Set `URGENT_ROOT` to the directory where you prepared [URGENT 2026 Track 1](https://github.com/urgent-challenge/urgent2026_challenge_track1/blob/main/utils/prepare_train_data.sh) or [URGENT 2025](https://github.com/urgent-challenge/urgent2025_challenge/blob/main/prepare_espnet_data.sh).

```sh
export URGENT_ROOT=/path/to/urgent2026_challenge_track1
speech-degrade coverage --seed 42 --count 512
```

The [training lists](docs/assets.md#urgent-training-noise) cover DNS5 noise, WHAM!, voice-filtered FSD50K, FMA medium and simulated wind. They can include music and incidental voices. Supply only recordings you have permission to use. No data is downloaded or bundled.

Without a corpus, choose `Augmenter(recorded_noise=0)`, `degrade(x, rate, recorded_noise=0)` or `--recorded-noise 0`. Otherwise a missing list raises an error on the first noise draw. Effects such as `effects=["room"]` need no noise files.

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

For a dataset, reuse one `Augmenter` and pass each example a different stable integer `index`. Use a global index across workers. A new index range gives a new set of draws for a subsequent epoch. Passing `effects=[]` selects identity. Omitting `effects` samples the configured distribution. Draw a recipe with `aug.plan(index)` before opening any audio.

## WebDataset

After installing speech-degrade, run `uv pip install webdataset` for the speech dataset reader in this example. Reading [noise and RIR shards](docs/assets.md#webdataset-shards) works with the base installation.

```python
import webdataset as wds
from speech_degrade import Augmenter, Library

assets = Library.from_webdataset(["noise.tar", "rir.tar"])
aug = Augmenter(seed=42, library=assets)
speech = wds.WebDataset(["speech.tar"], shardshuffle=False)
pairs = speech.map(aug.webdataset(epoch=0))
sample = next(iter(pairs))
repeated = aug.replay(sample["clean"], sample["sample_rate"], sample["trace"])
```

The transform reads mono WAV, FLAC or OGG bytes in memory. It also accepts a decoded `(waveform, sample_rate)` pair with shape `[samples]` or `[1, samples]`. For multiple tracks, select one with `aug.webdataset(audio_key="speech.flac")`. The optional `effects` argument works like `aug(..., effects=...)`.

Each new dictionary keeps the original fields and adds `clean`, `degraded`, `sample_rate` and `trace`. Existing fields with those names raise an error. Use `pairs.to_tuple("clean", "degraded")` before batching equal-length clips. Both waveforms are mono NumPy arrays with the same length. Encoded inputs are decoded to float32.

Use a unique string `__key__` per utterance across all speech shards. The transform derives the plan index from the key and epoch, independently of the shard location, shuffle order and worker count. For new draws, build the transform with a new epoch before starting the workers.

## Command line

```sh
speech-degrade apply speech.wav degraded.wav --seed 42 --index 0 --trace trace.json
speech-degrade apply speech.wav copy.wav --seed 42 --replay trace.json
speech-degrade apply speech.wav custom.wav --effects room,noise,band,codec --snr-db 5 15
speech-degrade apply speech.wav synthetic.wav --effects room,noise --recorded-noise 0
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

**Dry noise recordings are optional.** With a directory or an ordinary manifest entry, the room affects the talker and the recorded ambience retains its existing acoustics. To apply a separate source path to an isolated sound, explicitly mark its manifest entry `"dry": true`.

Place files under `assets/noise/<corpus>/<category>/` and `assets/rir/<corpus>/<room>/<mic>/`. A [JSONL manifest](docs/assets.md) also supports tagged indoor and outdoor recordings, dry sources, known direct arrivals and indexed tar members. You supply the data and its usage rights. Audio content is never fetched over the network.

## Sampling

`room → noise → eq → dynamics → clip → band → codec → loss` is the signal order. Opus losses happen during decoding. In the default mixed schedule, 80% of draws select each effect independently with probability 0.5. The remaining draws use indoor, call or street contexts. Both percentages describe probabilities. A finite run can have a different mix.

| Purpose | Python |
| --- | --- |
| Mixed training draws | `Augmenter()` |
| Fully independent effects | `Augmenter(scene_probability=0)` |
| Contextual scenes only | `Augmenter(scene_probability=1)` |

Use `--scene-probability` for the same control on the CLI. Explicit `effects` override sampling. The default probability of an identity plan is 0.3125%. These probabilities are design choices. They do not estimate the prevalence of real recording conditions or predict restoration quality.

See [the simulation model](docs/effects.md) for level conventions, room assumptions and codec behavior. Inspect the plans with `coverage` and run [the render audit](examples/audit.py) for actual waveforms and decay measurements.

## Development

```sh
uv venv
uv pip install -e . --group dev
uv run --no-sync pytest
uv run --no-sync python examples/audit.py --recorded-noise 0
uv build
```

For reproducible multithreaded training, set `PRA_NUM_THREADS=1` before starting Python and keep the same library versions. To include native codecs, install libopus and FFmpeg with libmp3lame and AAC encoding. Run `SPEECH_DEGRADE_TEST_CODECS=1 uv run --no-sync pytest` and `uv run --no-sync python examples/audit.py --recorded-noise 0 --native`. The audit renders a synthetic probe twice per plan, checks output length and exact replay, and reports room decay measurements. It does not save audio.

## License

[MIT](LICENSE) for the code. Third-party libraries, codecs and user-supplied recordings retain their respective terms.
