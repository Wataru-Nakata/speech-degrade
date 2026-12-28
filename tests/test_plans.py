"""Metadata-only tests. No waveform generation or file decoding."""

import json
import pickle
from collections import Counter
from itertools import combinations

import numpy as np
import pytest

from speech_degrade import CODECS, EFFECTS, NOISE_TYPES, ROOM_TYPES, Augmenter, Library
from speech_degrade._schedule import select


def test_coverage_matches_sampled_plans():
    aug = Augmenter(seed=42, codecs=CODECS, recorded_noise=0)
    report = aug.coverage(start=7)
    masks = [tuple(aug.plan(i)["effects"]) for i in range(7, 7 + report["count"])]
    assert report["possible"] == 256
    assert report["masks"] == len(set(masks))
    assert report["order"] == Counter(map(len, masks))
    assert report["pairs"]["room+noise"] == sum({"room", "noise"}.issubset(m) for m in masks)
    assert set(report["synthetic_noise"]) == set(NOISE_TYPES)
    assert set(report["synthetic_rooms"]) == set(ROOM_TYPES)
    assert set(report["codecs"]) == set(CODECS)
    assert set(report["receivers"]) == {"zero", "repeat", "plc", "fec"}
    json.dumps(report, allow_nan=False)


def test_mixed_schedule_distribution():
    # Test policy draws directly, without constructing thousands of room geometries.
    scenes, effects, pairs, masks = Counter(), Counter(), Counter(), set()
    aug = Augmenter(seed=42)
    assert aug.scene_probability == 0.2
    n = 8192
    for i in range(n):
        scene, names = select(aug.seed, i, None, scene_probability=aug.scene_probability)
        scenes[scene] += 1
        if scene == "independent":
            effects.update(names)
            pairs.update(combinations(names, 2))
            masks.add(tuple(names))
    independent = scenes["independent"]
    assert 0.78 < independent / n < 0.82
    assert set(scenes) == {"independent", "indoor", "street", "call"}
    assert len(masks) == 256
    assert all(0.47 < effects[name] / independent < 0.53 for name in EFFECTS)
    assert all(0.22 < pairs[pair] / independent < 0.28 for pair in combinations(EFFECTS, 2))


def test_scene_probability_and_isolated_effects():
    mixed = Augmenter(recorded_noise=0, seed=6)
    independent = Augmenter(recorded_noise=0, seed=6, scene_probability=0)
    contextual = Augmenter(recorded_noise=0, seed=6, scene_probability=1)
    for i in range(32):
        independent_plan = independent.plan(i)
        contextual_plan = contextual.plan(i)
        assert independent_plan["scene"] == "independent"
        assert contextual_plan["scene"] in ("indoor", "call", "street")
        plan = mixed.plan(i)
        expected = independent_plan if plan["scene"] == "independent" else contextual_plan
        assert plan == expected | {"scene_probability": 0.2}
        fixed = [a.plan(i, effects=["noise", "room"]) for a in (mixed, independent, contextual)]
        assert all(p == fixed[0] for p in fixed)


def test_index_is_order_independent_and_serializable():
    aug = Augmenter(recorded_noise=0, seed=np.int64(17))
    copy = pickle.loads(pickle.dumps(aug))
    indices = (1, 2**63, 700, 0, 2**64 - 1)
    plans = {i: aug.plan(i) for i in indices}
    for i in reversed(indices):
        assert json.loads(json.dumps(plans[i], allow_nan=False)) == copy.plan(i)
    assert aug.plan(5) != aug.plan(517)


def test_effects_can_be_isolated():
    aug = Augmenter(seed=5, recorded_noise=0)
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
        Augmenter(recorded_noise=0, room_types=["booth"], noise_types=["wind"], snr_db=(12, 12)).plan(
            i, effects=("room", "noise")
        )
        for i in range(8)
    ]
    for plan in plans:
        assert plan["room"]["profile"] == "booth"
        assert plan["noise"]["snr_db"] == 12
        assert [layer["category"] for layer in plan["noise"]["layers"]] == ["wind"]
    aug = Augmenter(seed=21, recorded_noise=0, scene_probability=1)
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
        {"scene_probability": -0.1},
        {"scene_probability": 1.1},
        {"scene_probability": True},
        {"scene_probability": np.nan},
        {"codecs": ["unknown"]},
        {"noise_types": []},
        {"room_types": ["hall", "hall"]},
        {"max_sources": 4},
        {"recorded_noise": -0.1},
        {"library": Library(), "recorded_noise": 1},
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


def test_default_urgent_noise(tmp_path, monkeypatch):
    monkeypatch.setenv("URGENT_ROOT", str(tmp_path))
    data = tmp_path / "data"
    train = data / "train_sources"
    train.mkdir(parents=True)
    (data / "noise_validation.scp").write_text("held_out 8000 ignore.wav\n")
    aug = Augmenter(seed=71)
    assert aug.plan(effects=["room"])["room"]["kind"] == "synthetic"
    with pytest.raises(FileNotFoundError, match="URGENT_ROOT"):
        aug.plan(effects=["noise"])
    (data / "noise_train.scp").write_text("other 16000 alternative.wav\n")
    assert Library.from_urgent(tmp_path).summary()["recordings"] == 1
    (train / "noise_scoures.scp").write_text("n 16000 one.wav\nn 48000 two.wav\n")
    (train / "wind_noise_scoures.scp").write_text("wind_noise_1 8000 wind.wav\n")
    ids = set()
    for i in range(40):
        plan = aug.plan(i, effects=["noise", "room"])
        assert len(plan["room"]["sources"]) == 1
        layers = plan["noise"]["layers"]
        assert all(layer["corpus"] == "urgent" and not layer["dry"] for layer in layers)
        assert len({layer["id"] for layer in layers}) == len(layers)
        ids.update(layer["id"] for layer in layers)
    assert ids == {"n@16000", "n@48000", "wind_noise_1@8000"}
    assert not Augmenter(recorded_noise=0).coverage(12)["recordings"]


@pytest.mark.parametrize("rows", ["", "id file", "a zero x", "a 8000 cat x |", "a 8000 x\na 8000 y"])
def test_invalid_urgent_list(tmp_path, rows):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/noise_train.scp").write_text(rows)
    with pytest.raises(ValueError):
        Library.from_urgent(tmp_path)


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
    aug = Augmenter(library=Library.from_manifest(manifest), scene_probability=1)
    for i in range(96):
        plan = aug.plan(i)
        if plan["scene"] in ("indoor", "call", "street"):
            expected = "outdoor" if plan["scene"] == "street" else "indoor"
            assert [layer["id"] for layer in plan["noise"]["layers"]] == [expected]
