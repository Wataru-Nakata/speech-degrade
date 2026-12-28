# Local audio libraries

A `Library` indexes recordings in memory and opens them on demand. Audio is resampled to the speech input rate.

## URGENT training noise

Point `URGENT_ROOT` at a trusted, prepared recipe root. The default is the working directory. You can also pass `library=Library.from_urgent("path/to/recipe")` in Python. The first matching layout wins.

| Official preparation | Paths relative to the recipe root |
| --- | --- |
| [2026 Track 1](https://github.com/urgent-challenge/urgent2026_challenge_track1/blob/main/utils/prepare_train_data.sh) | `data/train_sources/noise_scoures.scp` and, if present, `data/train_sources/wind_noise_scoures.scp` |
| [2025](https://github.com/urgent-challenge/urgent2025_challenge/blob/main/prepare_espnet_data.sh) | `data/noise_train.scp`, which already includes wind |

The spelling `scoures` follows the official script. Each row gives an ID, a rate in Hz and an absolute or recipe-relative audio path. Commands are never executed. Only these training lists are read. Check that their rows and partitions are correct before training.

```text
fsd50k_123 16000 ./fsd50k/resampled/FSD50K.dev_audio/123.wav
```

The package samples uniformly from the pooled rows, without replacement within a scene. It records `ID@rate` in the trace and checks the file rate at render time. The URGENT lists provide noise material. The package uses its own effect probabilities, SNR and room model.

The [challenge data table](https://urgent-challenge.github.io/urgent2026/track1/) describes DNS5 (AudioSet and Freesound), WHAM! at 48 kHz, human-voice-filtered FSD50K, Free Music Archive medium and simulated wind. Filter your local lists for usage rights and unwanted vocals. No additional talker is sampled. Existing recordings can contain voices.

## Directory layout

```text
assets/
  noise/
    field/
      weather/
        rain.flac
      transport/
        bus.wav
  rir/
    lab/
      office-2/
        mic-a/
          source-1.wav
          source-2.wav
        mic-b/
          source-1.wav
```

Use `Library.from_directory("assets")` or `--library assets`. WAV, FLAC and OGG are recognized subject to local decoder support. The labels come from the directory names. The path relative to the root serves as the trace ID. Recordings in this layout are treated as already spatialized. Each RIR is mono and represents one source position.

## Manifest

Use `Library.from_manifest("assets/index.jsonl")` or `--library assets/index.jsonl` for extra metadata. Each line is a JSON object. The following rows describe a separate example library.

```jsonl
{"id":"n1","kind":"noise","corpus":"local","category":"tools","path":"objects/tap.flac","dry":true,"environment":"indoor"}
{"id":"n2","kind":"noise","corpus":"local","category":"traffic","path":"field/road.wav","environment":"outdoor"}
{"id":"r1","kind":"rir","corpus":"lab","room":"r2","mic":"m1","path":"ir/01.wav","direct_sample":78}
{"id":"r2","kind":"rir","corpus":"lab","room":"r2","mic":"m1","path":"ir/02.wav","direct_sample":51}
```

- Give each row a unique `id` and a relative `path` to an existing file under the manifest directory. Use stable, non-sensitive labels. Order affects seeded draws. Supply trusted audio, archives and manifests.
- For indexed uncompressed tar shards, point `path` at the shard. Add integer `offset` and `size` fields in bytes for the encoded audio payload, up to 256 MiB per member. In Python's `tarfile` these are `TarInfo.offset_data` and `TarInfo.size`. Do not include the header. No archive member is extracted.
- `dry` defaults to false. Mark dry object sounds true to route them through the shared room. Leave naturally reverberant recordings unmarked to avoid applying a second room.
- `environment` may be `indoor`, `outdoor` or `any` (default). Indoor and call scenes prefer indoor and untagged recordings. Street scenes prefer outdoor and untagged recordings. When the library has no entries for a requested environment, all recordings are eligible. Independent and custom plans use the full library.
- `direct_sample` is a zero-based position in the original RIR. Without it, the largest absolute sample in the first five seconds is used. A strong late reflection can bias this estimate. Provide measured onsets when available.

## Sampling

A custom library replaces URGENT. `recorded_noise` is the probability of selecting a file per layer. It defaults to 1 for URGENT and custom noise libraries, and 0 for a custom RIR-only library. Set it to 0 for synthetic noise or a fraction to mix both. For a custom bank, draws first select a corpus uniformly, then an eligible category uniformly, then a recording uniformly. An ID is used at most once per scene. Short recordings are placed once, with no periodic looping. Long recordings get a random crop. Stereo and multichannel environmental recordings are averaged to mono. Silence or phase cancellation can make a crop unusable.

On a room draw the probability of using a measured room is `measured_rooms`. It defaults to 0.5 if measured responses are available and 0 otherwise. The sampler chooses a `(corpus, room)` pair uniformly, then a microphone. It draws distinct responses at that receiver for the speaker and dry sources until exhausted. A shortfall is reported in `plan["room"]["reused"]`. Additional microphone channels and source positions do not increase the number of rooms. Use `1.0` for either probability to restrict that component to local recordings. An undersized noise bank can yield fewer layers than requested.

## Curation

Keep training and evaluation libraries separate. Group clips by original recording, session and location before splitting them. Group responses by physical room. Audit speech, music, provenance, licensing and silence in field recordings before use. The package does not perform voice detection, consent checks, deduplication or dataset downloading. An environment tag alone cannot guarantee a single-speaker mixture.
