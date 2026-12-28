import io
import json
import tarfile

import numpy as np
import pytest
import soundfile as sf

from speech_degrade import Augmenter, Library


def _manifest(tmp_path, rows):
    p = tmp_path / "library.jsonl"
    p.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return p


def _event(rate=16000):
    x = np.zeros(rate // 10, dtype=np.float32)
    x[50:1200] = np.random.default_rng(56).normal(0, 0.1, 1150)
    return x


def _rir():
    h = np.zeros(1400)
    h[[32, 112, 456]] = [0.5, 0.83, 0.2]
    return h


def test_urgent_absolute_path_and_rate_check(tmp_path, probe, monkeypatch):
    monkeypatch.setenv("URGENT_ROOT", str(tmp_path))
    train = tmp_path / "data/train_sources"
    train.mkdir(parents=True)
    path = tmp_path / "wind.wav"
    sf.write(path, _event(), 16000)
    scp = train / "noise_scoures.scp"
    scp.write_text(f"wind 16000 {path}\n")
    x = probe()
    out = Augmenter()(x, 24000, effects=["noise"])
    assert out.trace["layers"][0]["source_rate"] == 16000
    scp.write_text(f"wind 48000 {path}\n")
    with pytest.raises(ValueError, match="sample rate"):
        Augmenter()(x, 24000, effects=["noise"])


def test_directory_tree_wet_noise_and_resampling(probe, tmp_path):
    event = tmp_path / "noise" / "archive" / "tools" / "sample.flac"
    rir = tmp_path / "rir" / "measurements" / "room1" / "mic1" / "p1.wav"
    event.parent.mkdir(parents=True)
    rir.parent.mkdir(parents=True)
    sf.write(event, np.column_stack([_event(), _event()]), 16000)
    sf.write(rir, _rir(), 8000)
    lib = Library.from_directory(tmp_path)
    aug = Augmenter(library=lib, recorded_noise=1, measured_rooms=1)
    x = probe()
    out = aug(x, 24000, effects=["room", "noise"])
    assert out.trace["foreground_rir"]["direct_sample"] == 112
    assert out.trace["layers"][0]["frames"] == 1600
    assert "rir" not in out.trace["layers"][0]
    assert len(out.trace["layers"]) == 1
    assert str(tmp_path) not in json.dumps(out.trace)
    assert out.audio.shape == x.shape
    aug.replay(x, 24000, out.trace)


@pytest.mark.parametrize("manifest", [False, True])
def test_recorded_ambience_bypasses_room_in_the_waveform(tmp_path, probe, manifest):
    x = probe()
    event = tmp_path / "noise" / "local" / "street" / "ambience.wav"
    event.parent.mkdir(parents=True)
    recorded = np.zeros_like(x)
    recorded[[1400, 1697, 2810]] = [0.6, -0.3, 0.1]
    sf.write(event, recorded, 24000, subtype="FLOAT")
    if manifest:
        row = dict(
            id="a",
            kind="noise",
            path=event.relative_to(tmp_path).as_posix(),
            corpus="local",
            category="street",
        )
        library = Library.from_manifest(_manifest(tmp_path, [row]))
    else:
        library = Library.from_directory(tmp_path)
    aug = Augmenter(seed=4, library=library, recorded_noise=1, snr_db=(12, 12))
    with_room = aug(x, 24000, effects=["room"])
    mixture = aug(x, 24000, effects=["room", "noise"])
    assert mixture.trace["plan"]["room"] == with_room.trace["plan"]["room"]
    assert len(mixture.trace["plan"]["room"]["sources"]) == 1
    assert not mixture.trace["plan"]["noise"]["layers"][0]["dry"]
    # Remove the common foreground and verify the actual noise, including its own echoes.
    residual = (
        mixture.audio.astype(float) / mixture.trace["pre_channel_gain"]
        - with_room.audio.astype(float) / with_room.trace["pre_channel_gain"]
    )
    np.testing.assert_allclose(residual / residual[1400], recorded / recorded[1400], atol=1e-6)


def test_indexed_tar_and_same_microphone_paths(tmp_path, probe):
    data = io.BytesIO()
    sf.write(data, _event(), 16000, format="FLAC")
    payload = data.getvalue()
    with tarfile.open(tmp_path / "events.tar", "w") as archive:
        member = tarfile.TarInfo("a.audio.flac")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))
    rows = [
        dict(
            kind="noise",
            id="a",
            path="events.tar",
            offset=512,
            size=len(payload),
            corpus="objects",
            category="hit",
            dry=True,
        )
    ]
    for i in (1, 2):
        p = tmp_path / f"r{i}.wav"
        sf.write(p, _rir(), 24000, subtype="FLOAT")
        rows.append(
            dict(
                kind="rir",
                id=f"r{i}",
                path=p.name,
                corpus="building",
                room="office",
                mic="A",
                direct_sample=32,
            )
        )
    manifest = _manifest(tmp_path, rows)
    aug = Augmenter(library=Library.from_manifest(manifest), recorded_noise=1, measured_rooms=1)
    x = probe()
    out = aug(x, 24000, effects=["room", "noise"])
    assert out.trace["foreground_rir"]["direct_sample"] == 32
    assert out.trace["foreground_rir"]["id"] != out.trace["layers"][0]["rir"]["id"]
    assert not out.trace["plan"]["room"]["reused"]
    assert set(out.trace["plan"]["room"]["paths"]) == {"r1", "r2"}
    aug.replay(x, 24000, out.trace)
    # Editing a response must invalidate the saved result, even when the IDs remain unchanged.
    for i in (1, 2):
        sf.write(tmp_path / f"r{i}.wav", _rir()[::-1], 24000, subtype="FLOAT")
    with pytest.raises(ValueError, match="mismatch"):
        aug.replay(x, 24000, out.trace)


def test_event_is_not_looped(tmp_path):
    file = tmp_path / "click.wav"
    sf.write(file, _event(), 16000)
    row = dict(kind="noise", path=file.name, id="event", corpus="tools", category="click")
    lib = Library.from_manifest(_manifest(tmp_path, [row]))
    x = np.full(32000, 0.01)
    result = Augmenter(library=lib, recorded_noise=1)(x, 16000, effects=["noise"])
    changed = np.flatnonzero(abs(result.audio - x) > 1e-6)
    assert 0 < np.ptp(changed) < 1600


def test_manifest_rejects_bad_paths_and_ranges(tmp_path):
    folder = tmp_path / "library"
    folder.mkdir()
    (tmp_path / "outside.wav").touch()
    (folder / "empty.wav").touch()
    row = dict(kind="noise", path="empty.wav", id="a", corpus="objects", category="click")
    for change in (
        dict(path="../outside.wav"),
        dict(size=2, offset=1),
        dict(offset=-1),
        dict(dry="true"),
        dict(kind="unknown"),
        dict(id=""),
    ):
        with pytest.raises(ValueError, match="line 1"):
            Library.from_manifest(_manifest(folder, [row | change]))
    with pytest.raises(ValueError, match="Duplicate"):
        Library.from_manifest(_manifest(folder, [row, row]))
    with pytest.raises(ValueError, match="Empty"):
        Library.from_manifest(_manifest(folder, []))


def test_invalid_silent_asset(tmp_path, probe):
    sf.write(tmp_path / "silent.wav", np.zeros(5000), 16000)
    row = dict(kind="noise", path="silent.wav", id="empty", corpus="tools", category="tap")
    lib = Library.from_manifest(_manifest(tmp_path, [row]))
    with pytest.raises(ValueError, match="Silent"):
        Augmenter(library=lib, recorded_noise=1)(probe(), 24000, effects=["noise"])
