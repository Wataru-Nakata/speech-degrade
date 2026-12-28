# Simulation model

## Schedule

A seed selects an independent permutation for each aligned 512-index cycle. Within each cycle the sampler allocates the following slots.

| Slots | Policy |
| ---: | --- |
| 256 | Every subset of the eight effects exactly once, including identity |
| 24 | Additional clean controls |
| 56 | Seven additional examples of each single effect |
| 80 | Indoor scene with a room, noise, one to three device effects and optional coding |
| 48 | Call with a room, noise, coding, device effects and possible burst loss |
| 48 | Street scene with noise, device effects, optional coding and possible burst loss |

The schedule has 263 room plans, 311 noise plans and 192 plans with both. Every pair occurs at least 64 times and every triple at least 32 times. Higher-order combinations may be physically unusual. Supply `effects` explicitly for a controlled test, or use `aug.coverage(count, start=...)` to inspect an actual training slice. Counts refer to planned operations. For example, no frames are erased from an input that fits in one 20 ms frame.

## Noise and levels

The sampler requests one, two or three layers with probabilities 1/2, 3/8 and 1/8, subject to `max_sources` and available materials. Layers use independent random streams. Up to two additional sources are set between 2 and 12 dB below the first by whole-clip RMS. The synthetic sources include these families.

| Model | Families |
| --- | --- |
| Continuous or modulated noise | white, pink, static, ventilation, wind, rain |
| Motor, mechanical and outdoor modulation | fan, hum, vacuum, engine, traffic, drill, insects |
| Irregular damped impacts | keyboard, cutlery, footsteps, hammer |

These are stochastic approximations. A family name describes a synthesis model. It does not count as an independent real recording. Use `noise_types=("rain", "traffic")` to limit generated sources. Context guides source selection for indoor, call and street plans.

The target SNR is uniform from −5 to 35 dB by default. `snr_db=(10, 10)` sets a fixed value. SNR uses the sum of the noise layers and the foreground after room convolution. Non-overlapping 20 ms foreground blocks within 40 dB of the loudest block are active. If the noise RMS in these blocks falls below a quarter of its overall RMS, the denominator is floored to avoid amplifying an event in a pause. The trace reports `mix.gain_limited` and the realized `mix.active_snr_db` (null for no overlap). Nonlinear recording and transmission effects can change this SNR. Peak attenuation before and after the channel keeps the output within full scale.

## Rooms

Each synthetic room samples three dimensions, six surface weights, a microphone and one position for each dry source. The first position is for the foreground. Positions are separated by at least 32 cm. The following bounds apply to the nominal mid-band decay.

| Profile | RT60 (s) |
| --- | ---: |
| booth | 0.11–0.25 |
| bedroom | 0.18–0.48 |
| tiled | 0.55–1.35 |
| office | 0.25–0.70 |
| meeting | 0.32–0.95 |
| corridor | 0.52–1.50 |
| classroom | 0.45–1.25 |
| hall | 0.85–2.20 |

Limit generated rooms with `room_types=("office", "meeting")`. The trace includes dimensions, microphone and emitter coordinates in metres, wall weights and nominal low, mid and high RT60s in seconds.

Early reflections use the [image method of Allen and Berkley](https://doi.org/10.1121/1.382599) through order seven. Paths use distance attenuation, linear fractional-sample placement and surface losses scaled by the Eyring relation. A stochastic late field fades in over a mixing interval based on mean free path. Its amplitude decays exponentially in three bands split at 500 Hz and 3 kHz. This hybrid model omits diffraction, detailed directivity, motion and non-rectangular geometry. The nominal RT60 guides the model. Measure the realized decay for your use case.

The direct path is aligned to sample zero. Convolution keeps the input length, truncates any remaining tail, and restores the source RMS before mixing. This keeps geometry and requested source levels independently controllable. The [audit](../examples/audit.py) uses [backward energy integration](https://www.ee.columbia.edu/~dpwe/papers/Schro65-reverb.pdf) and a linear fit from −5 to −25 dB extrapolated to a 60 dB decay. It also reports an early-to-late energy ratio with a 2.5 ms boundary.

## Device effects

EQ interpolates six gains along a linear-phase FIR response. Call and street plans can attenuate low frequencies more strongly. Level control varies between automatic gain control, compression and limiting, using a 5 ms envelope and a 45–300 ms release. Hard or soft clipping sets its threshold from the top 0.1–10% of nonzero sample magnitudes. Bandwidth reduction combines a high-pass with a polyphase downsampling and upsampling pair. It records the effective intermediate rate.

## Codecs and loss

By default [libsndfile](https://libsndfile.github.io/libsndfile/formats.html) encodes and decodes in memory. The available names are `mulaw` and `alaw` at 8 kHz, and `ima_adpcm` and `ms_adpcm` at 16, 24 or 32 kHz. The ADPCM rate in the plan excludes block overhead.

Enable native modes with `Augmenter(codecs=("opus", "mp3", "aac"))` or `--codecs opus,mp3,aac`. Use `Augmenter(codecs=CODECS)` after importing `CODECS` to mix all seven. A missing dependency raises an error when that mode is rendered.

- `opus` needs the [libopus shared library](https://opus-codec.org/docs/opus_api-1.5/group__opus__decoder.html) discoverable by the dynamic loader. The transport uses 48 kHz, 20 ms packets and compensates encoder lookahead with a pre-roll packet. With loss it uses decoder concealment or requests in-band FEC from the next received packet. FEC availability depends on the encoder. Recovery is never assumed.
- `mp3` and `aac` need FFmpeg on `PATH` with libmp3lame and AAC encoders respectively. They encode at 24 kHz using a temporary seekable container. Cross-correlation checks residual delay. The reported shift is in codec-rate samples. Encoded files are discarded at the end of the call.
- The loss budget is 3%, 9% or 15% of 20 ms frames. Consecutive losses are capped at 1, 4 or 10 frames. Short examples keep at least one frame. Outside Opus, loss uses zero filling or an attenuated repeat of the previous frame after decoding. This is a waveform approximation of receiver behavior.

All paths return to the original sample count and rate. Alignment does not imply phase preservation. The simulation does not establish perceptual realism or downstream improvement. Compare on independent field recordings when evaluating a restoration system.
