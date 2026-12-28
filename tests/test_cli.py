import json

import numpy as np
import soundfile as sf

from speech_degrade.cli import main


def test_apply_replay_and_protect_files(tmp_path, probe, monkeypatch):
    monkeypatch.setenv("URGENT_ROOT", str(tmp_path))
    (tmp_path / "data").mkdir()
    sf.write(tmp_path / "noise sample.wav", np.random.default_rng(5).normal(0, 0.04, 16000), 16000)
    (tmp_path / "data/noise_train.scp").write_text("fsd50k_test 16000 ./noise sample.wav\n")
    paths = [str(tmp_path / name) for name in ("mono.wav", "out.wav", "copy.wav", "recipe.json")]
    source, target, copy, trace = paths
    sf.write(source, probe(), 24000, subtype="FLOAT")
    command = [
        "apply",
        source,
        target,
        "--seed",
        "17",
        "--trace",
        trace,
        "--effects",
        "room,noise,codec",
    ]
    assert main(command) == 0
    recipe = json.loads((tmp_path / "recipe.json").read_text())
    assert recipe["plan"]["noise"]["layers"][0]["id"] == "fsd50k_test@16000"
    assert recipe["layers"][0]["source_rate"] == 16000
    assert "rir" not in recipe["layers"][0] and str(tmp_path) not in json.dumps(recipe)
    assert main(["apply", source, copy, "--seed", "17", "--replay", trace]) == 0
    assert main(command) != 0
    assert main(["apply", source, source]) != 0
    a, rate = sf.read(target)
    b, _ = sf.read(copy)
    assert rate == 24000 and a.shape == probe().shape
    np.testing.assert_array_equal(a, b)
    assert sf.info(target).subtype == "FLOAT"


def test_coverage(capsys):
    assert main(["coverage", "--recorded-noise", "0", "--count", "3"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["count"] == 3
    assert main(["coverage", "--recorded-noise", "0", "--count", "20", "--scene-probability", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["scenes"] == {"independent": 20}


def test_cli_errors(tmp_path, probe):
    source, output = str(tmp_path / "in.wav"), str(tmp_path / "out.wav")
    sf.write(source, np.column_stack([probe(), probe()]), 24000)
    assert main(["apply", source, output]) != 0
    assert main(["apply", source, output, "--trace", output]) != 0
    assert main(["coverage", "--codecs", "not-a-codec"]) != 0
    assert main(["coverage", "--recorded-noise", "0", "--count", "0"]) != 0
    assert main(["coverage", "--scene-probability", "2"]) != 0
