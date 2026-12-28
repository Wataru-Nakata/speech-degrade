import json

import numpy as np
import pytest

from speech_degrade import EFFECTS, NOISE_TYPES, ROOM_TYPES, Augmenter, Library, degrade, rooms
from speech_degrade._audio import RATES, activity, rms


@pytest.mark.parametrize("rate", RATES)
def test_all_effects_replay_odd_lengths(probe, rate):
    x = probe(rate, 0.39)[:-1]
    original = x.copy()
    aug = Augmenter(seed=345, recorded_noise=0)
    result = aug(x, rate, index=rate, effects=EFFECTS)
    assert result.audio.shape == x.shape
    assert result.audio.dtype == np.float32
    assert 0 < np.max(np.abs(result.audio)) <= 1
    assert not np.array_equal(result.audio, original)
    np.testing.assert_array_equal(x, original)
    saved = json.loads(json.dumps(result.trace, allow_nan=False))
    replay = aug.replay(x, rate, saved)
    np.testing.assert_array_equal(replay.audio, result.audio)


@pytest.mark.parametrize("settings", [{}, {"scene_probability": 0}, {"scene_probability": 1}])
def test_automatic_schedule_replay(probe, settings):
    x = probe()
    aug = Augmenter(seed=42, recorded_noise=0, **settings)
    result = aug(x, 24000)
    saved = json.loads(json.dumps(result.trace, allow_nan=False))
    np.testing.assert_array_equal(aug.replay(x, 24000, saved).audio, result.audio)
    np.testing.assert_array_equal(degrade(x, 24000, seed=42, recorded_noise=0, **settings), result.audio)
    if settings:
        with pytest.raises(ValueError, match="mismatch"):
            Augmenter(seed=42, recorded_noise=0).replay(x, 24000, saved)


def test_replay_fails_closed(probe):
    x = probe()
    aug = Augmenter(recorded_noise=0)
    trace = aug(x, 24000, effects=EFFECTS).trace
    with pytest.raises(ValueError, match="Input"):
        aug.replay(x * 0.5, 24000, trace)
    with pytest.raises(ValueError, match="Input"):
        aug.replay(x, 8000, trace)
    with pytest.raises(ValueError, match="mismatch"):
        Augmenter(seed=5, recorded_noise=0).replay(x, 24000, trace)
    trace["output_sha256"] = ""
    with pytest.raises(ValueError, match="mismatch"):
        aug.replay(x, 24000, trace)
    trace["plan"]["channel"]["codec"] = "not-an-executable"
    with pytest.raises(ValueError, match="mismatch"):
        aug.replay(x, 24000, trace)


def test_identity_and_silence(probe):
    x = probe()
    np.testing.assert_array_equal(degrade(x, 24000, effects=[]), x)
    result = Augmenter(recorded_noise=0)(np.zeros(23), 8000, effects=EFFECTS)
    assert result.trace["silence"]
    assert not np.any(result.audio)
    assert degrade(x[::2], 12000, effects=["eq"]).shape == x[::2].shape


@pytest.mark.parametrize("x", [[], [1, 2], [np.nan], [np.inf], [[0.4, 0.5]], [1.1], [1j]])
def test_guard_unsupported_input(x):
    with pytest.raises(ValueError):
        degrade(np.asarray(x), 16000)


@pytest.mark.parametrize("rate", [1, 47999, 16000.0, -1])
def test_guard_sample_rate(probe, rate):
    with pytest.raises(ValueError):
        degrade(probe(), rate)


@pytest.mark.parametrize("n", [1, 2, 3, 11, 159, 999])
def test_small_signals(n):
    x = np.full(n, 0.1)
    y = degrade(x, 8000, seed=n, recorded_noise=0, effects=EFFECTS)
    assert len(y) == n and np.isfinite(y).all()


@pytest.mark.parametrize("family", NOISE_TYPES)
def test_procedural_noise_snr(probe, family):
    aug = Augmenter(recorded_noise=0, noise_types=[family], snr_db=(7.0, 7.0))
    x = probe(16000, 1.3)
    result = aug(x, 16000, effects=["noise"])
    trace = result.trace
    assert trace["plan"]["noise"]["layers"][0]["category"] == family
    assert len(trace["layers"]) == 1
    active = activity(x, 16000)
    scale = trace["pre_channel_gain"] * trace["output_gain"]
    y = result.audio.astype(float) / scale
    observed = 20 * np.log10(rms(x[active]) / rms((y - x)[active]))
    assert observed == pytest.approx(trace["mix"]["active_snr_db"], abs=1e-4)
    if not trace["mix"]["gain_limited"]:
        assert observed == pytest.approx(7.0, abs=1e-4)


def test_distinct_spatial_sources_and_single_noise_control(probe):
    x = probe()
    aug = Augmenter(recorded_noise=0, noise_types=("fan", "footsteps", "keyboard"))
    i = next(i for i in range(128) if len(aug.plan(i, effects=["noise"])["noise"]["layers"]) == 3)
    out = aug(x, 24000, index=i, effects=["room", "noise"])
    assert [layer["rir"]["source"] for layer in out.trace["layers"]] == [1, 2, 3]
    assert out.trace["foreground_rir"]["source"] == 0
    assert out.trace["mix"]["active_snr_db"] == pytest.approx(out.trace["plan"]["noise"]["snr_db"])


@pytest.mark.parametrize("profile", ROOM_TYPES)
def test_synthetic_room_response(profile):
    rate = 16000
    room = Augmenter(room_types=[profile]).plan(effects=["room"])["room"]
    h, _ = rooms.impulse(room, 0, rate, 7, Library())
    assert h[0] == 1
    assert np.isfinite(h).all()
    assert len(h) > room["rt60_s"][1] * rate
    energy = np.cumsum(h[::-1] ** 2)[::-1]
    assert energy[rate // 30] > 0
    assert energy[-rate // 100] < energy[0] * 1e-4
    assert energy[rate // 30] > energy[-rate // 100]


@pytest.mark.parametrize("rate", [8000, 16000, 24000, 44100, 48000, 96000])
def test_pyroomacoustics_direct_and_first_reflection(rate):
    import pyroomacoustics as pra

    # One metre direct. The west wall image travels 2.5 m. Other walls are farther away.
    room = dict(
        size_m=[7.0, 7.0, 6.0],
        mic=[0.75, 3.0, 2.5],
        sources=[[1.75, 3.0, 2.5]],
        walls=[1.0] * 6,
        rt60_s=[0.6, 0.5, 0.4],
    )
    h, info = rooms._pra_early(room, 0, rate, 0.03)
    assert info["version"] == pra.__version__
    assert info["propagation_samples"] == pytest.approx(rate / 343)
    assert info["filter_delay_samples"] == pra.constants.get("frac_delay_length") // 2
    # Inspect the response before the direct-path normalization in the full renderer.
    assert np.argmax(np.abs(h)) == 0
    assert 0.75 < h[0] < 1.2
    first_echo = 5 + np.argmax(np.abs(h[5 : round(0.007 * rate)]))
    assert abs(first_echo - rate * 1.5 / 343) <= 1
    assert abs(h[first_echo]) > 0.1


def test_synthetic_engine_trace(probe):
    import pyroomacoustics as pra

    x = probe()
    aug = Augmenter(seed=5)
    out = aug(x, 24000, effects=["room"])
    assert out.trace["foreground_rir"]["version"] == pra.__version__


def test_impulse_response_character_changes_with_size():
    late = {}
    for profile in ("booth", "hall"):
        aug = Augmenter(seed=52, room_types=[profile])
        times = []
        for index in range(8):
            room = aug.plan(index, effects=["room"])["room"]
            h, _ = rooms.impulse(room, 0, 16000, index, Library())
            energy = np.cumsum(h[::-1] ** 2)[::-1]
            times.append(np.count_nonzero(energy >= energy[0] * 1e-3) / 16000)
        late[profile] = np.median(times)
    assert late["hall"] > 3 * late["booth"]
