import os

import numpy as np
import pytest
from scipy import signal

from speech_degrade import Augmenter, _channel

native = pytest.mark.skipif(
    os.environ.get("SPEECH_DEGRADE_TEST_CODECS") != "1",
    reason="Set SPEECH_DEGRADE_TEST_CODECS=1 with libopus and ffmpeg installed",
)


@pytest.mark.parametrize("frames", [1, 2, 10, 33, 300])
@pytest.mark.parametrize("burst", [1, 4, 10])
def test_burst_budget(frames, burst):
    lost = _channel._pattern(frames, 7, {"loss_rate": 0.09, "max_burst": burst})
    assert lost.sum() == min(frames - 1, max(1, round(0.09 * frames)))
    runs = np.diff(np.flatnonzero(np.diff(np.r_[False, lost, False].astype(int))))[::2]
    assert not runs.size or (runs <= burst).all()


@pytest.mark.parametrize("rate", [8000, 11025, 22050, 44100, 48000])
def test_frame_timing(rate):
    x = np.ones(rate)
    lost = np.zeros(50, dtype=bool)
    lost[[0, 21, 22, 49]] = True
    y = _channel._erase(x, rate, lost, "zero")
    for i in range(50):
        assert (y[round(i * rate / 50) : round((i + 1) * rate / 50)] == float(not lost[i])).all()
    y = _channel._erase(x, rate, lost, "repeat")
    assert y[round(22 * rate / 50)] == pytest.approx(0.72**2)


@pytest.mark.parametrize("codec", _channel.PORTABLE)
def test_default_codecs(codec, probe):
    x = probe(16000)
    aug = Augmenter(codecs=[codec])
    out = aug(x, 16000, effects=["codec"])
    assert out.trace["plan"]["channel"]["codec"] == codec
    assert out.audio.shape == x.shape
    assert not np.array_equal(out.audio, x)
    assert np.corrcoef(x, out.audio)[0, 1] > 0.35


@native
@pytest.mark.parametrize("codec, kbps", [("opus", 32), ("mp3", 48), ("aac", 64)])
def test_native_alignment(codec, kbps, probe):
    x = probe(24000, 1.3).astype(float)
    x = signal.sosfilt(signal.butter(4, 3400, fs=24000, output="sos"), x)
    y, _ = _channel.apply(x, 24000, 18, dict(codec=codec, kbps=kbps))
    corr = signal.correlate(y, x, method="fft")
    delay = int(np.argmax(corr)) - (len(x) - 1)
    assert abs(delay) <= 24
    assert x.shape == y.shape and np.isfinite(y).all()
    assert corr.max() / (np.linalg.norm(x) * np.linalg.norm(y)) > 0.45


@native
@pytest.mark.parametrize("receiver", ["fec", "plc"])
def test_native_packet_loss(probe, receiver):
    x = probe(16000, 6.0)
    cfg = dict(codec="opus", kbps=24, loss_rate=0.09, max_burst=4, receiver=receiver)
    y, stats = _channel.apply(x, 16000, 23, cfg)
    assert len(stats["missing"]) == 27 and stats["frames"] == 300
    assert 0 < stats["lookahead"] < 960
    assert y.shape == x.shape and np.isfinite(y).all() and np.any(y)
    np.testing.assert_array_equal(y, _channel.apply(x, 16000, 23, cfg)[0])
