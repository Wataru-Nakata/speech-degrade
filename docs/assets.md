# Local audio libraries

The default installation is self-contained. A `Library` adds field recordings and measured room impulse responses (RIRs). It stores an index in memory, opens selected assets on demand and resamples them to the input rate. A library can contain either type or both.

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
- `environment` may be `indoor`, `outdoor` or `any` (default). Indoor and call scenes prefer indoor and untagged recordings. Street scenes prefer outdoor and untagged recordings. When the library has no entries for a requested environment, all recordings are eligible. Factorial and custom plans use the full library.
- `direct_sample` is a zero-based position in the original RIR. Without it, the largest absolute sample in the first five seconds is used. A strong late reflection can bias this estimate. Provide measured onsets when available.

## Sampling

Each noise layer uses a recorded source with probability `recorded_noise`. The default is 0.5 when the library has noise recordings and zero otherwise. Draws first select a corpus uniformly, then an eligible category uniformly, then a recording uniformly. An ID is used at most once per scene. Short recordings are placed once, with no periodic looping. Long recordings get a random crop. Stereo and multichannel environmental recordings are averaged to mono. Silence or phase cancellation can make a crop unusable.

On a room draw the probability of using a measured room is `measured_rooms`. Its default follows the same rule. The sampler chooses a `(corpus, room)` pair uniformly, then a microphone. It draws distinct responses at that receiver for the speaker and dry sources until exhausted. A shortfall is reported in `plan["room"]["reused"]`. Additional microphone channels and source positions do not increase the number of rooms. Use `1.0` for either probability to restrict that component to local recordings. An undersized noise bank can yield fewer layers than requested.

## Curation

Keep training and evaluation libraries separate. Group clips by original recording, session and location before splitting them. Group responses by physical room. Audit speech, music, provenance, licensing and silence in field recordings before use. The package does not perform voice detection, consent checks, deduplication or dataset downloading. An environment tag alone cannot guarantee a single-speaker mixture.
