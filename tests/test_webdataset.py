import io
import json
import pickle
import tarfile

import numpy as np
import pytest
import soundfile as sf

from speech_degrade import Augmenter, Library
from speech_degrade.cli import main

NOISE = dict(kind="noise", corpus="objects", category="tools", dry=True, environment="indoor")
RIR = dict(kind="rir", corpus="lab", room="office", mic="a", direct_sample=2)


def _shard(path, *members, mode="w"):
    with tarfile.open(path, mode) as archive:
        for name, data in members:
            if isinstance(data, dict):
                data = json.dumps(data).encode()
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return path


def test_index_without_audio_decode(tmp_path, monkeypatch, capsys):
    key = "set.v2/" + "a" * 110
    meta = dict(NOISE, id="other", path="../outside.wav", offset=0, size=1)
    # A long key forces a PAX header. Neither the header size nor the JSON is a byte index.
    path = _shard(tmp_path / "a.tar", (key + ".json", meta), (key + ".audio.flac", b"opaque"))
    _shard(
        tmp_path / "b.tar", ("r1.wav", b"one"), ("r1.json", RIR), ("r2.ogg", b"two"), ("r2.json", RIR)
    )
    extract = tarfile.TarFile.extractfile

    def json_only(archive, member):
        assert member.name.endswith(".json")
        return extract(archive, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", json_only)
    lib = Library.from_webdataset(tmp_path)
    assert lib.summary() == dict(
        recordings=1, categories=1, noise_corpora=1, rooms=1, microphones=1, responses=2
    )
    assert lib._files[key].path == path
    with path.open("rb") as stream:
        stream.seek(lib._files[key].offset)
        assert stream.read(lib._files[key].size) == b"opaque"
    plan = Augmenter(library=lib, measured_rooms=1).plan(effects=["room", "noise"])
    layer = plan["noise"]["layers"][0]
    assert layer["id"] == key and layer["dry"]
    assert set(plan["room"]["paths"]) == {"r1", "r2"}
    for source in (path, tmp_path):
        assert main(["coverage", "--library", str(source), "--count", "2"]) == 0
        assert json.loads(capsys.readouterr().out)["count"] == 2


def test_scene_and_receiver_labels(tmp_path):
    noise = dict(corpus="field", recording="outdoors", scene="rain")
    room = dict(corpus="lab", recording="lab/room1", receiver=0)
    path = _shard(
        tmp_path / "bank.tar",
        ("n.audio.flac", b"a"),
        ("n.json", noise),
        ("r.audio.flac", b"b"),
        ("r.json", room),
    )
    aug = Augmenter(library=Library.from_webdataset(path), measured_rooms=1)
    plan = aug.plan(effects=["room", "noise"])
    assert plan["noise"]["layers"][0]["category"] == "rain"
    assert plan["room"]["room"] == "lab/room1" and plan["room"]["mic"] == "0"


def test_audio_only_shards_and_field_selection(tmp_path):
    paths = [
        _shard(tmp_path / "1.tar", ("noise/field/rain/a.wav", b"rain")),
        _shard(tmp_path / "2.tar", ("rir/lab/office/a/x.audio.flac", b"impulse")),
    ]
    lib = Library.from_webdataset(iter(paths))
    assert lib.summary()["recordings"] == lib.summary()["responses"] == 1
    multi = _shard(tmp_path / "multi.tar", ("a.ref.flac", b"data"), ("a.noise.wav", b"other"))
    lib = Library.from_webdataset(str(multi), defaults=NOISE, audio_key="noise.wav")
    assert lib._files["a"].size == len(b"other")
    with pytest.raises(ValueError, match="Missing audio field"):
        Library.from_webdataset(multi, defaults=NOISE, audio_key="missing")


@pytest.mark.parametrize(
    ("members", "error"),
    [
        ([], "Empty"),
        ([("a.wav", b"x"), ("a.WAV", b"y")], "Duplicate field"),
        ([("a.wav", b"x"), ("a.audio.flac", b"y")], "audio_key"),
        ([("a.json", NOISE)], "audio_key"),
        ([("a.wav", b"")], "size"),
        ([("a.wav", b"x"), ("a.json", b"[]")], "JSON object"),
        ([("a.wav", b"x"), ("a.json", b"{")], "a.tar"),
        ([("a.wav", b"x"), ("a.json", dict(NOISE, dry="false"))], "dry"),
        ([("a.wav", b"x"), ("a.json", dict(RIR, direct_sample=-1))], "direct_sample"),
        ([("../outside.wav", b"x")], "Invalid WebDataset member"),
        ([("a.wav", b"x"), ("b.wav", b"y"), ("a.wav", b"x")], "Duplicate ID"),
    ],
)
def test_bad_assets(tmp_path, members, error):
    path = _shard(tmp_path / "a.tar", *members)
    with pytest.raises(ValueError, match=error):
        Library.from_webdataset(path, defaults=NOISE)


def test_reject_duplicate_keys_and_compression(tmp_path):
    path = _shard(tmp_path / "a.tar", ("n.flac", b"x"), ("n.json", NOISE))
    with pytest.raises(ValueError, match="Duplicate ID n"):
        Library.from_webdataset([path, path])
    compressed = _shard(tmp_path / "b.tar", ("n.flac", b"x"), mode="w:gz")
    with pytest.raises(ValueError, match="uncompressed"):
        Library.from_webdataset(compressed, defaults=NOISE)
    with pytest.raises(ValueError, match="Empty"):
        Library.from_webdataset([])


def test_reject_links_and_truncated_payload(tmp_path):
    path = tmp_path / "bad.tar"
    with tarfile.open(path, "w") as archive:
        link = tarfile.TarInfo("a.wav")
        link.type = tarfile.SYMTYPE
        link.linkname = "../other.wav"
        archive.addfile(link)
    with pytest.raises(ValueError, match="regular"):
        Library.from_webdataset(path, defaults=NOISE)
    _shard(path, ("a.wav", b"123456"))
    with path.open("r+b") as stream:
        stream.truncate(514)
    with pytest.raises(ValueError, match="uncompressed|beyond"):
        Library.from_webdataset(path, defaults=NOISE)


def test_map_validation():
    aug = Augmenter(recorded_noise=0)
    with pytest.raises(ValueError, match="epoch"):
        aug.webdataset(epoch=-1)
    transform = aug.webdataset()
    with pytest.raises(ValueError, match="__key__"):
        transform({})
    for fields, error in [
        ({"json": b"{}"}, "audio_key"),
        ({"clean.wav": b"", "other.flac": b""}, "audio_key"),
        ({"wav": "path.wav"}, "encoded audio"),
        ({"trace": b"private"}, "already contains"),
    ]:
        with pytest.raises(ValueError, match=error):
            transform(dict(fields, __key__="example"))


def _encoded(x, rate, fmt="WAV"):
    data = io.BytesIO()
    sf.write(data, x, rate, format=fmt, subtype="FLOAT" if fmt == "WAV" else "PCM_24")
    return data.getvalue()


def test_online_pipeline_with_real_webdataset(tmp_path, probe):
    import webdataset as wds

    noise = _encoded(probe(16000), 16000, "FLAC")
    rir = _encoded(np.array([0, 0, 0.5, 0, 0.8]), 24000)
    assets = tmp_path / "assets.tar"
    with wds.TarWriter(str(assets)) as writer:
        writer.write({"__key__": "n", "audio.flac": noise, "json": NOISE})
        writer.write({"__key__": "r", "wav": rir, "json": RIR})
    speech = tmp_path / "speech.tar"
    x = probe()
    with wds.TarWriter(str(speech)) as writer:
        for key in ("a", "b"):
            writer.write({"__key__": key, "wav": _encoded(x, 24000), "json": {"speaker": 1}})
    aug = Augmenter(seed=19, library=Library.from_webdataset(assets), measured_rooms=1)
    transform = aug.webdataset(epoch=2, effects=iter(["noise", "room"]))
    dataset = wds.WebDataset([str(speech)], shardshuffle=False)
    first, second = dataset.map(transform)
    assert first["__key__"] == "a" and first["__url__"] == str(speech)
    assert json.loads(first["json"]) == {"speaker": 1}
    assert first["sample_rate"] == 24000
    np.testing.assert_array_equal(first["clean"], x)
    assert first["degraded"].shape == x.shape and first["degraded"].dtype == np.float32
    assert not np.array_equal(first["degraded"], x)
    assert first["trace"]["foreground_rir"]["direct_sample"] == 2
    assert first["trace"]["layers"][0]["source_rate"] == 16000
    assert first["trace"]["layers"][0]["rir"]["id"] == "r"
    assert first["trace"]["plan"]["index"] != second["trace"]["plan"]["index"]
    other_worker = pickle.loads(pickle.dumps(transform))
    next_epoch = aug.webdataset(epoch=3, effects=["noise", "room"])
    for saved in (second, first):
        original = {k: saved[k] for k in ("__key__", "wav", "json")}
        copied = other_worker(original)
        assert set(original) == {"__key__", "wav", "json"}
        assert copied["trace"] == saved["trace"]
        np.testing.assert_array_equal(copied["degraded"], saved["degraded"])
        replay = aug.replay(saved["clean"], saved["sample_rate"], saved["trace"])
        np.testing.assert_array_equal(replay.audio, saved["degraded"])
        assert next_epoch(original)["trace"]["plan"]["index"] != saved["trace"]["plan"]["index"]


def test_map_selects_track_and_accepts_decoded_mono(probe):
    x, rate = probe(), 24000
    aug = Augmenter(seed=7, recorded_noise=0)
    transform = aug.webdataset(audio_key="speech.wav", effects=[])
    sample = {"__key__": "s", "ref.wav": b"unused", "speech.wav": (x[None], rate)}
    decoded = transform(sample)
    encoded = transform({**sample, "speech.wav": _encoded(x, rate)})
    assert decoded["trace"] == encoded["trace"]
    np.testing.assert_array_equal(decoded["degraded"], x)
    for value in ((np.stack([x, x]), rate), _encoded(np.column_stack([x, x]), rate), b"broken"):
        with pytest.raises(ValueError, match="sample 's'"):
            transform({**sample, "speech.wav": value})
