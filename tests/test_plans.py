"""Metadata-only tests. No waveform generation or file decoding."""

import json
import pickle
from collections import Counter
from itertools import combinations

import numpy as np
import pytest

from speech_degrade import CODECS, CYCLE_SIZE, EFFECTS, NOISE_TYPES, ROOM_TYPES, Augmenter, Library


@pytest.mark.parametrize("seed, start", [(42, 0), (153, CYCLE_SIZE)])
def test_each_cycle_covers_all_subsets(seed, start):
    report = Augmenter(seed=seed, codecs=CODECS).coverage(start=start)
    assert report["masks"] == report["possible"] == 256
    assert report["order"][0] == 25
    assert report["order"][1] == 64
    assert report["effects"]["room"] == 263
    assert report["effects"]["noise"] == 311
    assert report["pairs"]["room+noise"] == 192
    assert min(report["pairs"].values()) >= 64
    assert min(report["triples"].values()) >= 32
    assert set(report["synthetic_noise"]) == set(NOISE_TYPES)
    assert set(report["synthetic_rooms"]) == set(ROOM_TYPES)
    assert set(report["codecs"]) == set(CODECS)
    assert set(report["receivers"]) == {"zero", "repeat", "plc", "fec"}
    json.dumps(report, allow_nan=False)


def test_index_is_order_independent_and_serializable():
    aug = Augmenter(seed=np.int64(17))
    copy = pickle.loads(pickle.dumps(aug))
    indices = (1, 2**63, 700, 0, 2**64 - 1)
    plans = {i: aug.plan(i) for i in indices}
    for i in reversed(indices):
        assert json.loads(json.dumps(plans[i], allow_nan=False)) == copy.plan(i)
    assert aug.plan(5) != aug.plan(5 + CYCLE_SIZE)


def test_effects_can_be_isolated():
    aug = Augmenter(seed=5)
    for i in range(15):
        joint = aug.plan(i, effects=reversed(EFFECTS))
        assert joint["effects"] == list(EFFECTS)
        alone = aug.plan(i, effects=["room"])["room"]
        for name in ("size_m", "rt60_s", "mic", "walls"):
            assert alone[name] == joint["room"][name]
        assert alone["sources"][0] == joint["room"]["sources"][0]
        assert aug.plan(i, effects=["noise"])["noise"] == joint["noise"]
        assert aug.plan(i, effects=["codec"])["channel"]["kbps"] == joint["channel"]["kbps"]
        assert aug.plan(i, effects=[])["effects"] == []
        points = [alone["mic"], *joint["room"]["sources"]]
        assert all(np.linalg.norm(np.subtract(p, q)) >= 0.32 for p, q in combinations(points, 2))
        assert all(np.all(np.array(p) < alone["size_m"]) and min(p) > 0 for p in points)
        layers = joint["noise"]["layers"]
        assert len({layer["category"] for layer in layers}) == len(layers)


def test_configured_subsets_and_scene_contexts():
    plans = [
        Augmenter(room_types=["booth"], noise_types=["wind"], snr_db=(12, 12)).plan(
            i, effects=("room", "noise")
        )
        for i in range(8)
    ]
    for plan in plans:
        assert plan["room"]["profile"] == "booth"
        assert plan["noise"]["snr_db"] == 12
        assert [layer["category"] for layer in plan["noise"]["layers"]] == ["wind"]
    aug = Augmenter(seed=21)
    for i in range(60):
        plan = aug.plan(i)
        if plan["scene"] == "street":
            assert "noise" in plan and "room" not in plan
        if plan["scene"] == "call":
            assert {"room", "noise", "codec"}.issubset(plan["effects"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1},
        {"seed": True},
        {"seed": 2**64},
        {"seed": 0.25},
        {"codecs": ["unknown"]},
        {"noise_types": []},
        {"room_types": ["hall", "hall"]},
        {"max_sources": 4},
        {"recorded_noise": 0.5},
        {"measured_rooms": 1},
        {"snr_db": (1, -1)},
        {"snr_db": (0, np.nan)},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        Augmenter(**kwargs)


def test_invalid_request():
    aug = Augmenter()
    for effects in (["noise", "noise"], ["unlisted"], "band"):
        with pytest.raises(ValueError):
            aug.plan(effects=effects)
    with pytest.raises(ValueError):
        aug.plan(-1)
    with pytest.raises(ValueError):
        aug.coverage(0)


def test_hierarchy_resists_skew_without_loading_audio(tmp_path):
    inventory = []
    for i in range(21):
        p = tmp_path / f"{i}.wav"
        p.touch()
        inventory.append(
            dict(
                id=f"r{i}",
                path=p.name,
                kind="rir",
                corpus="c",
                room="small" if i == 0 else "large",
                mic="mic",
            )
        )
        inventory.append(
            dict(
                id=f"n{i}",
                path=p.name,
                kind="noise",
                corpus="c",
                category="rare" if i == 0 else "common",
                dry=True,
            )
        )
    p = tmp_path / "index.jsonl"
    p.write_text("".join(json.dumps(row) + "\n" for row in inventory), encoding="utf-8")
    lib = Library.from_manifest(p)
    assert lib.summary() == dict(
        recordings=21, categories=2, noise_corpora=1, rooms=2, microphones=2, responses=21
    )
    aug = Augmenter(library=lib, recorded_noise=1, measured_rooms=1)
    counts = Counter()
    for i in range(240):
        plan = aug.plan(i, effects=["noise", "room"])
        room = plan["room"]
        counts[room["room"]] += 1
        layers = plan["noise"]["layers"]
        counts[layers[0]["category"]] += 1
        assert len(set(room["paths"])) == (1 if room["reused"] else 1 + len(layers))
        assert room["paths"][0] == aug.plan(i, effects=["room"])["room"]["paths"][0]
        assert len(set(layer["id"] for layer in layers)) == len(layers)
    assert 85 < counts["small"] < 155
    assert 85 < counts["rare"] < 155


def test_tagged_recordings_follow_context(tmp_path):
    rows = []
    for name in ("indoor", "outdoor"):
        (tmp_path / name).touch()
        rows.append(dict(kind="noise", environment=name, id=name, category=name, corpus="c", path=name))
    manifest = tmp_path / "tagged.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    aug = Augmenter(library=Library.from_manifest(manifest), recorded_noise=1)
    for i in range(96):
        plan = aug.plan(i)
        if plan["scene"] in ("indoor", "call", "street"):
            expected = "outdoor" if plan["scene"] == "street" else "indoor"
            assert [layer["id"] for layer in plan["noise"]["layers"]] == [expected]
